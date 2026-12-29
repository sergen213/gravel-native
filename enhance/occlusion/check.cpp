#include "check.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>

// A floor to the horizon, a wall standing on it and sky, as UE would leave them in depth, normals and View block.
// The corner has an exact answer. With an argument, writes the pictures there as PGM.
namespace {
using check::require;
struct Vec { float x, y, z; };
Vec operator*(Vec a, float s) { return {a.x * s, a.y * s, a.z * s}; }
Vec operator+(Vec a, Vec b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
constexpr float radius = 95, nearPlane = 10; // cm

struct Memory { VkDeviceMemory handle{}; void* map{}; };
Memory allocate(const check::Gpu& gpu, VkMemoryRequirements needs, VkMemoryPropertyFlags wanted) {
    VkPhysicalDeviceMemoryProperties types;
    vkGetPhysicalDeviceMemoryProperties(gpu.physical, &types);
    uint32_t type = 0;
    while (type < types.memoryTypeCount && !(needs.memoryTypeBits >> type & 1 &&
           (types.memoryTypes[type].propertyFlags & wanted) == wanted)) ++type;
    require(type < types.memoryTypeCount, "memory type");
    const VkMemoryAllocateInfo info{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, needs.size, type};
    Memory memory;
    require(vkAllocateMemory(gpu.device, &info, nullptr, &memory.handle), "vkAllocateMemory");
    if (wanted & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT)
        require(vkMapMemory(gpu.device, memory.handle, 0, VK_WHOLE_SIZE, 0, &memory.map), "vkMapMemory");
    return memory;
}
struct Buffer {
    VkBuffer handle{};
    Memory memory;
    Buffer(const check::Gpu& gpu, VkDeviceSize size, VkMemoryPropertyFlags extra = 0) {
        const VkBufferCreateInfo info{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, nullptr, 0, size,
            VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT};
        require(vkCreateBuffer(gpu.device, &info, nullptr, &handle), "vkCreateBuffer");
        VkMemoryRequirements needs;
        vkGetBufferMemoryRequirements(gpu.device, handle, &needs);
        memory = allocate(gpu, needs, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT | extra);
        vkBindBufferMemory(gpu.device, handle, memory.handle, 0);
    }
    void destroy(VkDevice device) {
        vkDestroyBuffer(device, handle, nullptr);
        vkFreeMemory(device, memory.handle, nullptr);
    }
};
struct Target {
    gravel::Picture picture{};
    Memory memory;
    VkImageAspectFlags aspects;
    Target(const check::Gpu& gpu, VkExtent2D size, VkFormat format, VkImageUsageFlags usage, VkImageLayout layout) {
        const bool depth = format == VK_FORMAT_D32_SFLOAT_S8_UINT;
        aspects = depth ? VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT : VK_IMAGE_ASPECT_COLOR_BIT;
        VkImageCreateInfo info{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO, nullptr, 0, VK_IMAGE_TYPE_2D, format,
            {size.width, size.height, 1}, 1, 1, VK_SAMPLE_COUNT_1_BIT, VK_IMAGE_TILING_OPTIMAL,
            usage | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT};
        picture = {{}, {}, format, size, layout};
        require(vkCreateImage(gpu.device, &info, nullptr, &picture.image), "vkCreateImage");
        VkMemoryRequirements needs;
        vkGetImageMemoryRequirements(gpu.device, picture.image, &needs);
        memory = allocate(gpu, needs, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        vkBindImageMemory(gpu.device, picture.image, memory.handle, 0);
        const VkImageViewCreateInfo view{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO, nullptr, 0, picture.image,
            VK_IMAGE_VIEW_TYPE_2D, format, {}, {depth ? VkImageAspectFlags(VK_IMAGE_ASPECT_DEPTH_BIT) : aspects, 0, 1, 0, 1}};
        require(vkCreateImageView(gpu.device, &view, nullptr, &picture.view), "vkCreateImageView");
    }
    void destroy(VkDevice device) {
        vkDestroyImageView(device, picture.view, nullptr);
        vkDestroyImage(device, picture.image, nullptr);
        vkFreeMemory(device, memory.handle, nullptr);
    }
};

struct Commands {
    const check::Gpu& gpu;
    VkCommandPool pool{};
    VkCommandBuffer cmd{};
    explicit Commands(const check::Gpu& gpu) : gpu(gpu) {
        const VkCommandPoolCreateInfo info{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, nullptr,
                                           VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT, gpu.family};
        require(vkCreateCommandPool(gpu.device, &info, nullptr, &pool), "vkCreateCommandPool");
        const VkCommandBufferAllocateInfo one{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, nullptr, pool,
                                              VK_COMMAND_BUFFER_LEVEL_PRIMARY, 1};
        require(vkAllocateCommandBuffers(gpu.device, &one, &cmd), "vkAllocateCommandBuffers");
    }
    template <class Record> void run(Record record) {
        const VkCommandBufferBeginInfo begin{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr,
                                             VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT};
        require(vkBeginCommandBuffer(cmd, &begin), "vkBeginCommandBuffer");
        record();
        require(vkEndCommandBuffer(cmd), "vkEndCommandBuffer");
        const VkSubmitInfo info{VK_STRUCTURE_TYPE_SUBMIT_INFO, nullptr, 0, nullptr, nullptr, 1, &cmd};
        require(gravel::submit(gpu.queue, 1, &info, {}), "submit");
        require(gravel::framePresented(gpu.queue), "framePresented");
        require(gravel::waitIdle(gpu.device), "waitIdle");
    }
    void move(const Target& image, VkImageLayout from, VkImageLayout to) {
        const VkImageMemoryBarrier barrier{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr, VK_ACCESS_MEMORY_WRITE_BIT,
            VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT, from, to, VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED,
            image.picture.image, {image.aspects, 0, 1, 0, 1}};
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 0, nullptr,
                             0, nullptr, 1, &barrier);
    }
};

int wrong = 0;
void expect(bool good, const char* what) {
    if (!good) ++wrong, std::fprintf(stderr, "WRONG: %s\n", what);
}
struct Error {
    double sum{}, worst{};
    int count{};
    void add(double e) { sum += e, worst = std::max(worst, std::abs(e)), ++count; }
    double mean() const { return sum / count; }
};

// The rendered part `rect` of images of `size`, `frames` times.
void scene(const check::Gpu& gpu, VkExtent2D size, VkRect2D rect, int frames, const char* folder) {
    // The camera looks a little to the side and down, so a wrong matrix order cannot pass. UE's world has Z up.
    const float yaw = 0.35f, pitch = -0.15f, height = 150;
    const Vec forward{std::cos(pitch) * std::cos(yaw), std::cos(pitch) * std::sin(yaw), std::sin(pitch)};
    const Vec right{-std::sin(yaw), std::cos(yaw), 0};
    const Vec up{-std::sin(pitch) * std::cos(yaw), -std::sin(pitch) * std::sin(yaw), std::cos(pitch)};
    const int w = int(rect.extent.width), h = int(rect.extent.height);
    const float zoomY = 3.4568f, zoomX = zoomY * h / w; // As in the game.
    const float jitterX = 0.37f * 2 / w, jitterY = 0.31f * 2 / h;

    Buffer view(gpu, 1824);
    auto* rows = static_cast<float (*)[4]>(view.memory.map);
    std::memset(rows, 0, 1824);
    const float axes[3][3]{{right.x, up.x, forward.x}, {right.y, up.y, forward.y}, {right.z, up.z, forward.z}};
    for (int i = 0; i < 3; ++i) std::memcpy(rows[8 + i], axes[i], 12);
    rows[11][3] = 1;
    rows[24][0] = zoomX, rows[25][1] = zoomY, rows[26][0] = jitterX, rows[26][1] = jitterY, rows[26][3] = 1;
    rows[27][2] = nearPlane;

    // Everything outside the rendered part is a trap: a near surface, which would darken the borders.
    const size_t pixels = size_t(size.width) * size.height;
    Buffer upload(gpu, pixels * 8), readback(gpu, pixels, VK_MEMORY_PROPERTY_HOST_CACHED_BIT);
    auto* depths = static_cast<float*>(upload.memory.map);
    auto* normals = reinterpret_cast<uint32_t*>(depths + pixels);
    std::fill_n(depths, pixels, 0.9f);
    std::fill_n(normals, pixels, 0u);
    constexpr float wallX = 1000, wallTop = 400, wallEnd = 500;
    std::vector<float> expected(size_t(w) * h), away(size_t(w) * h); // Distance from the camera, 0 is sky.
    for (int y = 0; y < h; ++y) for (int x = 0; x < w; ++x) {
        const float ndcX = (x + 0.5f) / w * 2 - 1, ndcY = 1 - (y + 0.5f) / h * 2;
        const Vec ray = forward + right * ((ndcX - jitterX) / zoomX) + up * ((ndcY - jitterY) / zoomY);
        float distance = 0, visible = 1;
        uint32_t normal = 0;
        const auto corner = [](float t) { // An endless wall at distance t, for rays of length `radius`.
            const float s = std::min(t / radius, 1.0f);
            return 1 - (std::acos(s) - s * std::sqrt(1 - s * s)) / float(M_PI);
        };
        const float toFloor = ray.z < 0 ? -height / ray.z : 0, toWall = wallX / ray.x;
        const float wallZ = height + ray.z * toWall;
        if (wallZ > 0 && wallZ < wallTop && ray.y * toWall < wallEnd) {
            distance = toWall, visible = corner(wallZ), normal = 0 | 512 << 10 | 512 << 20;
        } else if (toFloor > 0) {
            distance = toFloor, normal = 512 | 512 << 10 | 1023 << 20;
            if (ray.x * toFloor < wallX && ray.y * toFloor < wallEnd) visible = corner(wallX - ray.x * toFloor);
        }
        // The filter carries a little of the crease further out than the rays reach.
        const float beyond = distance == toWall ? wallZ : wallX - ray.x * toFloor;
        if (distance && beyond >= radius && beyond < 2 * radius) visible = -1;
        // Around the end of the wall the formula does not hold.
        if (distance && std::abs(ray.y * distance - wallEnd) < 2 * radius && std::abs(ray.x * distance - wallX) < 2 * radius)
            visible = -1;
        const size_t at = size_t(y + rect.offset.y) * size.width + x + rect.offset.x;
        depths[at] = distance > 0 ? nearPlane / distance : 0;
        normals[at] = normal | 3u << 30;
        expected[size_t(y) * w + x] = visible;
        away[size_t(y) * w + x] = distance;
    }

    Target depth(gpu, size, VK_FORMAT_D32_SFLOAT_S8_UINT, VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT,
                 VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL);
    Target normal(gpu, size, VK_FORMAT_A2B10G10R10_UNORM_PACK32, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT,
                  VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
    Target target(gpu, size, VK_FORMAT_R8_UNORM, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_STORAGE_BIT,
                  VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL);
    Commands commands(gpu);
    const auto cmd = commands.cmd;
    constexpr auto from = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, to = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
    commands.run([&] {
        for (auto* image : {&depth, &normal, &target}) commands.move(*image, VK_IMAGE_LAYOUT_UNDEFINED, to);
        VkBufferImageCopy copy{0, 0, 0, {VK_IMAGE_ASPECT_DEPTH_BIT, 0, 0, 1}, {}, {size.width, size.height, 1}};
        vkCmdCopyBufferToImage(cmd, upload.handle, depth.picture.image, to, 1, &copy);
        copy.bufferOffset = pixels * 4, copy.imageSubresource.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
        vkCmdCopyBufferToImage(cmd, upload.handle, normal.picture.image, to, 1, &copy);
        const VkClearColorValue untouched{{0.2f}};
        const VkImageSubresourceRange all{VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        vkCmdClearColorImage(cmd, target.picture.image, to, &untouched, 1, &all);
        for (auto* image : {&depth, &normal, &target}) commands.move(*image, to, image->picture.layout);
    });

    const VkQueryPoolCreateInfo two{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO, nullptr, 0, VK_QUERY_TYPE_TIMESTAMP, 2};
    VkQueryPool queries;
    require(vkCreateQueryPool(gpu.device, &two, nullptr, &queries), "vkCreateQueryPool");
    VkPhysicalDeviceProperties properties;
    vkGetPhysicalDeviceProperties(gpu.physical, &properties);
    std::vector<double> times;
    std::vector<uint8_t> before(pixels), after(pixels);
    for (int frame = 0; frame < frames; ++frame) {
        commands.run([&] {
            vkCmdResetQueryPool(cmd, queries, 0, 2);
            vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, queries, 0);
            require(gravel::occlusion::cortao(cmd, depth.picture, normal.picture, {view.handle, 0, 1824}, rect, target.picture),
                    "cortao");
            vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, queries, 1);
            commands.move(target, target.picture.layout, from);
            const VkBufferImageCopy copy{0, 0, 0, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, {}, {size.width, size.height, 1}};
            vkCmdCopyImageToBuffer(cmd, target.picture.image, from, readback.handle, 1, &copy);
            commands.move(target, from, target.picture.layout);
        });
        uint64_t ticks[2];
        require(vkGetQueryPoolResults(gpu.device, queries, 0, 2, sizeof(ticks), ticks, 8, VK_QUERY_RESULT_64_BIT), "timestamps");
        times.push_back((ticks[1] - ticks[0]) * double(properties.limits.timestampPeriod) * 1e-6);
        if (frame >= frames - 2) {
            before.swap(after);
            std::memcpy(after.data(), readback.memory.map, pixels);
        }
    }

    Error crease, contact, flat, sky, noise;
    int outside = 0;
    for (int y = 0; y < int(size.height); ++y) for (int x = 0; x < int(size.width); ++x) {
        const size_t at = size_t(y) * size.width + x;
        const int px = x - rect.offset.x, py = y - rect.offset.y;
        if (px < 0 || py < 0 || px >= w || py >= h) {
            outside += after[at] != 51;
            continue;
        }
        const double seen = after[at] / 255.0, change = (after[at] - before[at]) / 255.0;
        const size_t in = size_t(py) * w + px;
        const float wanted = expected[in];
        if (wanted < 0) continue;
        if (!away[in]) sky.add(1 - seen);
        else if (wanted < 1) {
            crease.add(seen - wanted);
            if (wanted < 0.55) contact.add(seen);
            noise.add(change * change);
        } else flat.add(1 - seen);
    }
    std::sort(times.begin(), times.end());
    std::fprintf(stderr, "%dx%d at %d,%d of %ux%u: contact %.3f, crease error mean %+.4f, noise %.4f; "
                "flat occlusion mean %.5f worst %.4f; sky worst %.4f; %.3f ms median, %.3f fastest\n",
                w, h, rect.offset.x, rect.offset.y, size.width, size.height, contact.mean(), crease.mean(),
                std::sqrt(noise.mean()), flat.mean(), flat.worst, sky.worst, times[times.size() / 2], times[0]);
    if (folder) {
        char path[512];
        std::snprintf(path, sizeof(path), "%s/ao-%dx%d.pgm", folder, w, h);
        std::FILE* file = std::fopen(path, "wb");
        require(file, "picture file");
        std::fprintf(file, "P5 %u %u 255\n", size.width, size.height);
        std::fwrite(after.data(), 1, pixels, file);
        std::fclose(file);
    }
    require(crease.count > 1000 && flat.count > 1000 && sky.count > 1000, "scene shows crease, flat areas and sky");
    expect(outside == 0, "nothing outside the rendered part is written");
    expect(sky.worst == 0, "sky stays at 1");
    expect(flat.mean() < 0.0005 && flat.worst < 0.03, "flat areas stay at 1");
    // Exact is 0.5 to 0.55 at the contact. CORTAO's own limits make a floor seen at a low angle occlude too little.
    expect(contact.mean() < 0.65 && std::abs(crease.mean()) < 0.1, "the crease is as dark as it should be");

    vkDestroyQueryPool(gpu.device, queries, nullptr);
    vkDestroyCommandPool(gpu.device, commands.pool, nullptr);
    for (auto* image : {&depth, &normal, &target}) image->destroy(gpu.device);
    for (auto* buffer : {&view, &upload, &readback}) buffer->destroy(gpu.device);
}
} // namespace

int main(int count, char** arguments) {
    const char* folder = count > 1 ? arguments[1] : nullptr;
    check::Gpu gpu;
    require(gpu.abilities.cortao, "ability");
    scene(gpu, {1300, 740}, {{13, 7}, {1281, 719}}, 3, folder); // Odd, and only a part of the images.
    scene(gpu, {3840, 2160}, {{0, 0}, {3840, 2160}}, 60, folder);

    // A request that cannot work says no and leaves the module usable.
    const VkCommandBuffer none{};
    require(!gravel::occlusion::cortao(none, {}, {}, {}, {{0, 0}, {16, 16}}, {}), "refuses missing images");
    scene(gpu, {1920, 1080}, {{0, 0}, {1920, 1080}}, 20, folder);
    const int bad = gpu.finish() || wrong;
    if (!bad) std::puts("occlusion: ok");
    return bad;
}
