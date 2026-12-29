#include "scene.hpp"
#include "rays_gather.comp.h"

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstring>
#include <map>
#include <mutex>
#include <unordered_map>
#include <utility>
#include <vector>

namespace gravel::rays {
namespace {
constexpr uint32_t mostDraws = 4096, mostBuilds = 128, trianglesPerBuild = 160'000;
constexpr VkDeviceSize meshBytes = 128ull << 20, meshScratch = 48ull << 20, triangleBytes = 36;
constexpr VkDeviceSize cameraStride = 1024; // Any storage buffer may start there.
constexpr uint32_t patience = 600; // Builds that an unused mesh survives when room is short.

struct Note { // As in rays_gather.comp.
    VkDeviceAddress rows, structure;
    uint32_t kind, unused[3];
};
struct Push {
    VkDeviceAddress notes, instances, view, camera;
    uint32_t count;
};
static_assert(sizeof(Note) == 32);

struct MeshHash {
    size_t operator()(const Mesh& mesh) const {
        uint64_t hash = 0, words[sizeof(Mesh) / 8];
        static_assert(sizeof(Mesh) == 48);
        std::memcpy(words, &mesh, sizeof(mesh));
        for (const auto word : words) {
            hash = (hash ^ word) * 0x9e3779b97f4a7c15u;
            hash ^= hash >> 32;
        }
        return hash;
    }
};
struct Built {
    VkAccelerationStructureKHR structure{};
    VkDeviceAddress address{};
    VkDeviceSize offset{}, bytes{}, vertexBytes{};
    uint64_t used{};
};
// UE cuts its vertex and index buffers out of 1 MiB blocks and fills each with one copy.
struct Block {
    VkDeviceAddress address{};
    std::map<VkDeviceSize, VkDeviceSize> uploads; // Bytes by offset.
    std::vector<Mesh> meshes;                     // That were built from it.
};
struct Freed {
    uint64_t frame;
    VkDeviceSize offset, bytes;
};
struct Placed {
    Mesh mesh;
    VkDeviceAddress rows;
};
struct Batch { // The draws since the last build.
    VkCommandBuffer cmd{};
    uint64_t frame{};
    std::vector<Placed> placed;
    uint32_t first{}, next{}, captures{}, refused{}; // Triangles.
    VkDescriptorBufferInfo view{};
};
struct World {
    sotr::Device gpu{};
    VkDeviceSize alignment{};
    sotr::Block storage, scratch, triangles, instances, cameras;
    sotr::FrameArena arena;
    VkAccelerationStructureKHR top{}, moving{};
    VkDeviceAddress movingAddress{};
    VkPipelineLayout layout{};
    VkPipeline gather{};
    std::map<VkDeviceSize, VkDeviceSize> room; // Free ranges of the storage.
    std::vector<Freed> freed;
    std::unordered_map<Mesh, Built, MeshHash> meshes;
    Batch batch;
    Scene scene;
    uint64_t builds{};
    VkDeviceSize used{}; // By meshes.
};
World world;
// Resources come and go on several threads. Guards the blocks, and what forgetting a mesh touches.
std::mutex access;
std::unordered_map<VkBuffer, Block> blocks;
std::atomic<bool> off{};

constexpr VkDeviceSize alignUp(VkDeviceSize n, VkDeviceSize to) { return (n + to - 1) / to * to; }

void giveBack(VkDeviceSize offset, VkDeviceSize bytes) {
    auto next = world.room.lower_bound(offset);
    if (next != world.room.end() && next->first == offset + bytes) {
        bytes += next->second;
        next = world.room.erase(next);
    }
    if (next != world.room.begin()) {
        auto& last = *std::prev(next);
        if (last.first + last.second == offset) {
            last.second += bytes;
            return;
        }
    }
    world.room.emplace(offset, bytes);
}
bool take(VkDeviceSize bytes, VkDeviceSize& offset) {
    for (auto it = world.room.begin(); it != world.room.end(); ++it) {
        if (it->second < bytes) continue;
        offset = it->first;
        const auto rest = it->second - bytes;
        world.room.erase(it);
        if (rest) world.room.emplace(offset + bytes, rest);
        return true;
    }
    return false;
}
// With the mutex. A structure and its place wait until the frames that trace it are done.
void drop(std::unordered_map<Mesh, Built, MeshHash>::iterator it) {
    for (const auto buffer : {it->first.indices, it->first.positions})
        if (const auto block = blocks.find(buffer); block != blocks.end()) std::erase(block->second.meshes, it->first);
    if (it->second.structure) {
        retire(world.gpu, it->second.structure);
        world.freed.push_back({sotr::frameValue() + 1, it->second.offset, it->second.bytes});
        world.used -= it->second.bytes;
    }
    world.meshes.erase(it);
}
// With the mutex: everything that reads these bytes.
void dropFrom(Block& block, VkBuffer buffer, VkDeviceSize offset, VkDeviceSize bytes) {
    const auto meshes = block.meshes; // drop() edits the list.
    for (const auto& mesh : meshes) {
        const auto it = world.meshes.find(mesh);
        if (it == world.meshes.end()) continue;
        const auto touches = [&](VkBuffer source, VkDeviceSize at, VkDeviceSize size) {
            return source == buffer && at < offset + bytes && offset < at + size;
        };
        if (touches(mesh.indices, mesh.indexAt, mesh.count * (mesh.wide ? 4ull : 2ull)) ||
            touches(mesh.positions, mesh.positionAt, it->second.vertexBytes)) drop(it);
    }
}
// With the mutex. Bytes from `offset` to the end of the upload that holds it, or none.
VkDeviceSize uploaded(const Block& block, VkDeviceSize offset) {
    auto it = block.uploads.upper_bound(offset);
    if (it == block.uploads.begin()) return 0;
    --it;
    return it->first + it->second > offset ? it->first + it->second - offset : 0;
}

struct Build {
    VkAccelerationStructureGeometryKHR geometry{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR};
    VkAccelerationStructureBuildGeometryInfoKHR info{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR};
    VkAccelerationStructureBuildRangeInfoKHR range{};
    VkAccelerationStructureBuildSizesInfoKHR sizes{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR};

    void measure(VkAccelerationStructureTypeKHR type, VkBuildAccelerationStructureFlagsKHR flags) {
        info.type = type;
        info.flags = flags;
        info.mode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR;
        info.geometryCount = 1;
        info.pGeometries = &geometry;
        vkGetAccelerationStructureBuildSizesKHR(world.gpu.device, VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR, &info,
                                                &range.primitiveCount, &sizes);
    }
    void begin(uint32_t vertices, VkDeviceAddress positions) {
        geometry.geometryType = VK_GEOMETRY_TYPE_TRIANGLES_KHR;
        geometry.flags = VK_GEOMETRY_OPAQUE_BIT_KHR;
        auto& data = geometry.geometry.triangles;
        data = {VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_TRIANGLES_DATA_KHR};
        data.vertexFormat = VK_FORMAT_R32G32B32_SFLOAT;
        data.vertexData.deviceAddress = positions;
        data.vertexStride = 12;
        data.maxVertex = vertices - 1;
        data.indexType = VK_INDEX_TYPE_NONE_KHR;
    }
    // Once, and traced for as long as the mesh lives.
    void mesh(const Mesh& m, VkDeviceSize vertexBytes, VkDeviceAddress indices, VkDeviceAddress positions) {
        begin(uint32_t(vertexBytes / 12), positions + m.positionAt);
        auto& data = geometry.geometry.triangles;
        data.indexType = m.wide ? VK_INDEX_TYPE_UINT32 : VK_INDEX_TYPE_UINT16;
        data.indexData.deviceAddress = indices + m.indexAt;
        range = {m.count / 3, 0, m.base, 0};
        measure(VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR, VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR);
    }
    // Every frame anew.
    void captured(uint32_t first, uint32_t count) {
        begin(3 * mostTriangles, world.triangles.address);
        range = {count, uint32_t(first * triangleBytes), 0, 0};
        measure(VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR, VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_BUILD_BIT_KHR);
    }
    void top(uint32_t count) {
        geometry.geometryType = VK_GEOMETRY_TYPE_INSTANCES_KHR;
        auto& data = geometry.geometry.instances;
        data = {VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_INSTANCES_DATA_KHR};
        data.data.deviceAddress = world.instances.address;
        range = {count, 0, 0, 0};
        measure(VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR, VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR);
    }
};
void build(VkCommandBuffer cmd, std::vector<Build>& builds) {
    std::vector<VkAccelerationStructureBuildGeometryInfoKHR> infos;
    std::vector<const VkAccelerationStructureBuildRangeInfoKHR*> ranges;
    infos.reserve(builds.size());
    ranges.reserve(builds.size());
    for (auto& one : builds) {
        one.info.pGeometries = &one.geometry; // The vector may have moved it.
        infos.push_back(one.info);
        ranges.push_back(&one.range);
    }
    vkCmdBuildAccelerationStructuresKHR(cmd, uint32_t(infos.size()), infos.data(), ranges.data());
}
VkAccelerationStructureKHR create(VkDeviceSize offset, VkDeviceSize bytes, VkAccelerationStructureTypeKHR type) {
    VkAccelerationStructureCreateInfoKHR info{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR};
    info.buffer = world.storage.buffer;
    info.offset = offset;
    info.size = bytes;
    info.type = type;
    VkAccelerationStructureKHR out;
    return vkCreateAccelerationStructureKHR(world.gpu.device, &info, nullptr, &out) == VK_SUCCESS ? out : VkAccelerationStructureKHR{};
}
VkDeviceAddress addressOf(VkAccelerationStructureKHR structure) {
    const VkAccelerationStructureDeviceAddressInfoKHR info{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_DEVICE_ADDRESS_INFO_KHR,
                                                          nullptr, structure};
    return vkGetAccelerationStructureDeviceAddressKHR(world.gpu.device, &info);
}
VkDeviceAddress addressOf(VkBuffer buffer) {
    const VkBufferDeviceAddressInfo info{VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO, nullptr, buffer};
    return vkGetBufferDeviceAddress(device().device, &info); // Also before open().
}

// Everything that a frame may need, at the first draw, so that no later frame waits for memory.
bool open() {
    if (world.scene.structure) return true;
    world.gpu = device();
    VkPhysicalDeviceAccelerationStructurePropertiesKHR limits{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_PROPERTIES_KHR};
    VkPhysicalDeviceProperties2 properties{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, &limits};
    vkGetPhysicalDeviceProperties2(world.gpu.physical, &properties);
    world.alignment = std::max(limits.minAccelerationStructureScratchOffsetAlignment, 1u);
    Build moving, top;
    moving.captured(0, mostTriangles);
    top.top(mostDraws);
    const auto topBytes = alignUp(top.sizes.accelerationStructureSize, 256);
    const auto movingBytes = alignUp(moving.sizes.accelerationStructureSize, 256);
    const auto scratch = std::max(moving.sizes.buildScratchSize + meshScratch, top.sizes.buildScratchSize) + 2 * world.alignment;
    constexpr VkBufferUsageFlags shader = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
    constexpr VkBufferUsageFlags input = shader | VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR;
    constexpr auto local = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
    const auto fail = [](const char* what) {
        stop(what);
        return false;
    };
    if (!createBlock(world.gpu, topBytes + movingBytes + meshBytes,
                     VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
                     local, world.storage) ||
        !createBlock(world.gpu, scratch, shader, local, world.scratch) ||
        !createBlock(world.gpu, mostTriangles * triangleBytes, input, local, world.triangles) ||
        !createBlock(world.gpu, mostDraws * sizeof(VkAccelerationStructureInstanceKHR), input, local, world.instances) ||
        !createBlock(world.gpu, cameraSlots * cameraStride, shader, local, world.cameras) ||
        !(world.arena.buffer() || world.arena.open(world.gpu, 2 * mostDraws * sizeof(Note), shader))) return fail("not enough video memory");
    world.top = create(0, topBytes, VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR);
    world.moving = create(topBytes, movingBytes, VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR);
    if (!world.layout) world.layout = pushLayout({}, sizeof(Push), VK_SHADER_STAGE_COMPUTE_BIT);
    if (world.layout && !world.gather) world.gather = compile(rays_gather, sizeof(rays_gather), world.layout);
    if (!world.top || !world.moving || !world.gather) return fail("the driver refused its objects");
    world.movingAddress = addressOf(world.moving);
    world.room.emplace(topBytes + movingBytes, meshBytes);
    world.scene.structure = world.top;
    std::fprintf(stderr, "[Gravel] Ray scene: %.0f MiB for structures, %.0f to build them, %.0f for captured triangles\n",
                 double(world.storage.size) / (1 << 20), double(world.scratch.size) / (1 << 20), double(world.triangles.size) / (1 << 20));
    return true;
}
// The batch for draws on this command buffer. Draws that never got their build are left behind: their triangles may
// still be on the way, so nothing is written over them, and their buffers may be gone.
Batch* batchFor(VkCommandBuffer cmd) {
    if (off || !open()) return nullptr;
    auto& batch = world.batch;
    if (const auto frame = sotr::frameValue(); batch.cmd != cmd || batch.frame != frame) {
        batch.cmd = cmd;
        batch.frame = frame;
        batch.placed.clear();
        batch.first = batch.next;
        batch.captures = batch.refused = 0;
    }
    return &batch;
}
} // namespace

bool working() { return !off; }
void stop(const char* why, int code) {
    if (!off.exchange(true)) std::fprintf(stderr, "[Gravel] Ray tracing off: %s (%d)\n", why, code);
}
VkPipelineLayout pushLayout(VkDescriptorSetLayout set, uint32_t bytes, VkShaderStageFlags stages) {
    const VkPushConstantRange range{stages, 0, bytes};
    const VkPipelineLayoutCreateInfo info{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0, set ? 1u : 0u, &set, 1, &range};
    VkPipelineLayout out;
    return vkCreatePipelineLayout(device().device, &info, nullptr, &out) == VK_SUCCESS ? out : VkPipelineLayout{};
}
VkPipeline compile(const uint32_t* code, size_t bytes, VkPipelineLayout layout) {
    const VkShaderModuleCreateInfo module{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, nullptr, 0, bytes, code};
    VkComputePipelineCreateInfo info{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
    info.layout = layout;
    info.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
    info.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    info.stage.pName = "main";
    if (vkCreateShaderModule(device().device, &module, nullptr, &info.stage.module) != VK_SUCCESS) return {};
    VkPipeline out{};
    const auto result = vkCreateComputePipelines(device().device, {}, 1, &info, nullptr, &out);
    vkDestroyShaderModule(device().device, info.stage.module, nullptr);
    return result == VK_SUCCESS ? out : VkPipeline{};
}
VkDeviceAddress addressOf(const VkDescriptorBufferInfo& info) { return addressOf(info.buffer) + info.offset; }

void buffer(VkBuffer handle, const VkBufferCreateInfo& info) {
    if (off || !(info.usage & (VK_BUFFER_USAGE_VERTEX_BUFFER_BIT | VK_BUFFER_USAGE_INDEX_BUFFER_BIT)) ||
        !(info.usage & VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR)) return;
    std::lock_guard lock(access);
    blocks.insert_or_assign(handle, Block{});
}
void forget(VkBuffer handle) {
    std::lock_guard lock(access);
    const auto it = blocks.find(handle);
    if (it == blocks.end()) return;
    dropFrom(it->second, handle, 0, VK_WHOLE_SIZE / 2);
    blocks.erase(it);
}
void written(VkBuffer handle, VkDeviceSize offset, VkDeviceSize bytes) {
    std::lock_guard lock(access);
    const auto found = blocks.find(handle);
    if (found == blocks.end() || !bytes) return;
    auto& block = found->second;
    dropFrom(block, handle, offset, bytes);
    // Older uploads lose what this one covers. A block that is cut out again rarely starts at the same place.
    auto it = block.uploads.lower_bound(offset);
    if (it != block.uploads.end() && it->first == offset && it->second == bytes) return; // Like most copies: the same again.
    if (it != block.uploads.begin()) {
        auto& [at, size] = *std::prev(it);
        size = std::min(size, offset - at);
    }
    while (it != block.uploads.end() && it->first < offset + bytes) it = block.uploads.erase(it);
    block.uploads.emplace(offset, bytes);
}

bool place(VkCommandBuffer cmd, const Mesh& mesh, VkDeviceAddress rows) {
    auto* batch = batchFor(cmd);
    if (!batch) return true; // Nothing else works either.
    {
        std::lock_guard lock(access);
        const auto indices = blocks.find(mesh.indices), positions = blocks.find(mesh.positions);
        if (indices == blocks.end() || positions == blocks.end() ||
            uploaded(indices->second, mesh.indexAt) < mesh.count * (mesh.wide ? 4ull : 2ull)) return false;
        const auto bytes = uploaded(positions->second, mesh.positionAt);
        if (bytes < 36 || mesh.base >= bytes / 12) return false;
        const auto [it, fresh] = world.meshes.try_emplace(mesh);
        if (fresh) {
            it->second.vertexBytes = bytes;
            indices->second.meshes.push_back(mesh);
            if (mesh.positions != mesh.indices) positions->second.meshes.push_back(mesh);
        }
        it->second.used = world.builds;
    }
    if (batch->placed.size() + 1 < mostDraws) batch->placed.push_back({mesh, rows});
    else ++batch->refused;
    return true;
}
VkDeviceAddress reserve(VkCommandBuffer cmd, uint32_t triangles) {
    auto* batch = batchFor(cmd);
    if (!batch) return 0;
    if (triangles > mostTriangles - batch->next) {
        ++batch->refused;
        return 0;
    }
    const auto at = world.triangles.address + batch->next * triangleBytes;
    batch->next += triangles;
    ++batch->captures;
    return at;
}
void setView(const VkDescriptorBufferInfo& view) { world.batch.view = view; }
const Scene& scene() { return world.scene; }
VkDescriptorBufferInfo cameraOf(uint64_t build) { return {world.cameras.buffer, build % cameraSlots * cameraStride, cameraBytes}; }

bool build(VkCommandBuffer cmd) {
    auto& batch = world.batch;
    if (off || batch.cmd != cmd || batch.frame != sotr::frameValue() || !batch.view.buffer ||
        (batch.placed.empty() && batch.next == batch.first)) return false;
    batch.cmd = {}; // Whatever happens, these draws are done with.
    auto notes = world.arena.next() ? world.arena.take((batch.placed.size() + 1) * sizeof(Note)) : sotr::FrameArena::Slice{};
    if (!notes.data) return false; // The GPU is far behind. The next frame tries again.
    frameTiming();

    auto& tally = world.scene.tally;
    tally = {uint32_t(batch.placed.size()), 0, 0, batch.captures, batch.next - batch.first, batch.refused, 0};
    std::vector<Build> builds;
    const auto scratchAt = alignUp(world.scratch.address, world.alignment);
    VkDeviceSize scratch = 0;
    uint32_t count = 0;
    const auto note = [&](VkDeviceAddress rows, VkDeviceAddress structure, Kind kind) {
        const Note one{rows, structure, kind, {}};
        std::memcpy(notes.data + count++ * sizeof(one), &one, sizeof(one));
    };
    if (tally.triangles) {
        Build one;
        one.captured(batch.first, tally.triangles);
        one.info.dstAccelerationStructure = world.moving;
        one.info.scratchData.deviceAddress = scratchAt;
        scratch = alignUp(one.sizes.buildScratchSize, world.alignment);
        builds.push_back(one);
        note(0, world.movingAddress, Captured);
    }
    {
        std::lock_guard lock(access);
        std::erase_if(world.freed, [](const Freed& f) {
            if (!sotr::completed(f.frame)) return false;
            giveBack(f.offset, f.bytes);
            return true;
        });
        const auto scratchLimit = scratch + meshScratch;
        uint32_t triangles = 0;
        bool full = false;
        for (const auto& draw : batch.placed) {
            const auto it = world.meshes.find(draw.mesh);
            if (it == world.meshes.end()) continue; // UE has written to it again since the draw.
            auto& mesh = it->second;
            // Only what this command buffer draws: UE can free anything else while the GPU still reads it.
            if (!mesh.structure && !full && builds.size() < mostBuilds &&
                (!triangles || triangles + draw.mesh.count / 3 <= trianglesPerBuild)) {
                auto& indices = blocks.at(draw.mesh.indices);
                auto& positions = blocks.at(draw.mesh.positions);
                if (!indices.address) indices.address = addressOf(draw.mesh.indices);
                if (!positions.address) positions.address = addressOf(draw.mesh.positions);
                Build one;
                one.mesh(draw.mesh, mesh.vertexBytes, indices.address, positions.address);
                const auto needed = alignUp(one.sizes.buildScratchSize, world.alignment);
                const auto bytes = alignUp(one.sizes.accelerationStructureSize, 256);
                VkDeviceSize offset;
                if (scratch + needed <= scratchLimit && take(bytes, offset)) {
                    mesh.structure = create(offset, bytes, VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR);
                    if (mesh.structure) {
                        mesh.address = addressOf(mesh.structure);
                        mesh.offset = offset;
                        mesh.bytes = bytes;
                        world.used += bytes;
                        one.info.dstAccelerationStructure = mesh.structure;
                        one.info.scratchData.deviceAddress = scratchAt + scratch;
                        scratch += needed;
                        triangles += draw.mesh.count / 3;
                        builds.push_back(one);
                    } else giveBack(offset, bytes);
                } else full = true;
            }
            if (mesh.structure) note(draw.rows, mesh.address, Static);
            else ++tally.waiting;
        }
        if (full && world.used > meshBytes / 2) // Room for the next frames.
            for (auto it = world.meshes.begin(); it != world.meshes.end();)
                if (const auto old = it++; old->second.used + patience < world.builds) drop(old);
        tally.meshes = uint32_t(world.meshes.size());
        tally.used = world.used;
        ++world.builds;
    }

    // UE's copies filled the buffers of new meshes, the capture filled ours. Earlier frames still trace and build.
    sotr::barrier(cmd, sotr::anyWrite, sotr::buildInput | sotr::buildRead | sotr::buildWrite | sotr::computeRead | sotr::computeWrite);
    begin(cmd, Stage::Meshes);
    if (!builds.empty()) build(cmd, builds);
    end(cmd, Stage::Meshes);
    ++world.scene.build;
    begin(cmd, Stage::Instances);
    const Push push{notes.address, world.instances.address, addressOf(batch.view), addressOf(cameraOf(world.scene.build)), count};
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, world.gather);
    vkCmdPushConstants(cmd, world.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(push), &push);
    vkCmdDispatch(cmd, (count + 63) / 64, 1, 1);
    sotr::barrier(cmd, sotr::computeWrite | sotr::buildWrite, sotr::buildInput | sotr::buildRead | sotr::buildWrite);
    std::vector<Build> top(1);
    top[0].top(count);
    top[0].info.dstAccelerationStructure = world.top;
    top[0].info.scratchData.deviceAddress = scratchAt;
    build(cmd, top);
    // Rays may start, and the captures of the next frame may write over the triangles.
    constexpr sotr::Use capture{VK_PIPELINE_STAGE_2_GEOMETRY_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT};
    sotr::barrier(cmd, sotr::buildWrite | sotr::computeWrite, sotr::traceRead | sotr::computeRead | capture);
    end(cmd, Stage::Instances);
    batch.first = batch.next = 0;
    batch.placed.clear();
    world.scene.view = batch.view;
    world.scene.frame = batch.frame;
    return true;
}

void restWorld() {
    std::lock_guard lock(access);
    if (!world.scene.structure) return;
    // What is known about UE's buffers stays, or nothing could be built from them later.
    for (auto& [handle, block] : blocks) block.meshes.clear();
    for (const auto& [mesh, built] : world.meshes) retire(world.gpu, built.structure);
    world.meshes.clear();
    for (const auto structure : {std::exchange(world.top, {}), std::exchange(world.moving, {})}) retire(world.gpu, structure);
    for (auto* block : {&world.storage, &world.scratch, &world.triangles, &world.instances, &world.cameras}) retire(world.gpu, *block);
    world.room.clear();
    world.freed.clear();
    world.used = 0;
    world.batch = {};
    world.scene.structure = {}; // Also says that the next draw has to open it again.
    world.scene.frame = 0;
    std::fputs("[Gravel] Ray scene: given back\n", stderr);
}
void closeWorld() {
    std::lock_guard lock(access);
    if (const auto handle = world.gpu.device) {
        for (const auto& [mesh, built] : world.meshes)
            if (built.structure) vkDestroyAccelerationStructureKHR(handle, built.structure, nullptr);
        for (const auto structure : {world.top, world.moving})
            if (structure) vkDestroyAccelerationStructureKHR(handle, structure, nullptr);
        vkDestroyPipeline(handle, world.gather, nullptr);
        vkDestroyPipelineLayout(handle, world.layout, nullptr);
        for (auto* block : {&world.storage, &world.scratch, &world.triangles, &world.instances, &world.cameras})
            if (block->buffer) destroyBlock(handle, *block);
        world.arena.close();
    }
    world = {};
    blocks.clear();
    off = false;
}
} // namespace gravel::rays
