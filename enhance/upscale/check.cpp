// A small scene drawn on the CPU the way UE hands it over: jittered, reversed depth, velocity only where something moved
// on its own. The motion must match the scene, and the upscaled picture must come close to the scene without aliasing.
//
// upscale_check                 The checks.
// upscale_check time [w h]      GPU time per upscaler for that output, 3840x2160 without it.
#include "check.hpp"
#include "core.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstring>
#include <string_view>
#include <thread>
#include <utility>

namespace {
using gravel::Scaler;
using check::require;
struct Vec { double x, y, z; };
using Color = std::array<float, 3>;

// ---- Scene, in cm. The ground, a striped wall and a board that slides past.
constexpr double nearPlane = 10;
constexpr double jitters[8][2]{{-.16397, .28401}, {-.20800, -.36027}, {.17216, .14446}, {-.43047, .15668},
                               {.04853, -.27523}, {.06476, .36728}, {-.14718, -.05357}, {.36696, -.30792}};
struct Camera {
    Vec at{};
    double yaw{}, scaleX{}, scaleY{};
    Vec toView(Vec p) const {
        const double x = p.x - at.x, z = p.z - at.z, c = std::cos(yaw), s = std::sin(yaw);
        return {c * x - s * z, p.y - at.y, s * x + c * z};
    }
    Vec toWorld(Vec v) const { // Directions only.
        const double c = std::cos(yaw), s = std::sin(yaw);
        return {c * v.x + s * v.z, v.y, -s * v.x + c * v.z};
    }
    std::array<double, 2> project(Vec p) const {
        const Vec v = toView(p);
        return {v.x * scaleX / v.z, v.y * scaleY / v.z};
    }
};
struct Hit {
    Color color{};
    double depth{}; // View z, zero for the sky.
    Vec point{};
    bool board{};
};
struct Scene {
    Camera camera;
    double board{}; // Its position.
    float light = 1;

    Hit look(double x, double y) const { // Screen in -1..1, y up, without jitter.
        const Vec ray = camera.toWorld({x / camera.scaleX, y / camera.scaleY, 1});
        Hit hit;
        double nearest = 1e30;
        const auto at = [&](double t) { return Vec{camera.at.x + ray.x * t, camera.at.y + ray.y * t, camera.at.z + ray.z * t}; };
        const auto odd = [](double v) { return (long(std::floor(v)) & 1) != 0; };
        const auto take = [&](double t, Color c, bool moving) {
            nearest = t; // The ray advances one unit of view z per unit of t.
            hit = {{c[0] * light, c[1] * light, c[2] * light}, t, at(t), moving};
        };
        if (const double t = (1200 - camera.at.z) / ray.z; t > 0) {
            const Vec p = at(t);
            const double u = p.x - board;
            if (std::abs(u) < 180 && p.y > 20 && p.y < 300)
                take(t, odd(u / 14) != odd(p.y / 14) ? Color{1.6f, .3f, .1f} : Color{.1f, .2f, .9f}, true);
        }
        if (const double t = (3000 - camera.at.z) / ray.z; t > 0 && t < nearest) {
            const Vec p = at(t);
            if (p.y > 0 && p.y < 700) take(t, odd((p.x + p.y * .35) / 17) ? Color{.9f, .8f, .5f} : Color{.08f, .1f, .12f}, false);
        }
        if (const double t = -camera.at.y / ray.y; t > 0 && t < nearest) {
            const Vec p = at(t);
            if (p.z < 3000) take(t, odd(p.x / 60) != odd(p.z / 60) ? Color{.45f, .5f, .4f} : Color{.05f, .06f, .05f}, false);
        }
        if (nearest == 1e30) hit.color = {2.5f * light, 3.f * light, 4.f * light};
        return hit;
    }
};
Scene sceneAt(double frame, VkExtent2D size, bool moving, float light) {
    Scene s;
    const double t = moving ? frame : 0;
    s.camera = {{3.1 * t, 150, 7 * t}, .0012 * t, 1.9444, 1.9444 * size.width / size.height};
    s.board = -500 + 9 * t;
    s.light = light;
    return s;
}

template <class F> void rowsInParallel(uint32_t height, F&& body) {
    std::vector<std::jthread> threads;
    for (uint32_t t = 0; t < 4; ++t)
        threads.emplace_back([=, &body] { for (uint32_t y = t; y < height; y += 4) body(y); });
}

// ---- What UE's images hold.
uint32_t packFloat(float v, int mantissa) {
    if (!(v > 0)) return 0;
    const uint32_t bits = std::bit_cast<uint32_t>(v) + (1u << (22 - mantissa));
    const int exponent = int(bits >> 23) - 112;
    if (exponent <= 0) return 0;
    return std::min(uint32_t(exponent) << mantissa | (bits & 0x7fffff) >> (23 - mantissa), (31u << mantissa) - 1);
}
uint32_t packColor(const Color& c) { return packFloat(c[0], 6) | packFloat(c[1], 6) << 11 | packFloat(c[2], 5) << 22; }

// Below 100 % UE hands over its finished picture. This stands for its tonemapper. Pictures are compared in these values.
float tone(float v, float light) { return v / (light + v); }
uint32_t packFinished(const Color& c, float light) { // Blue first, sRGB.
    uint32_t out = 0xff;
    for (float v : c) {
        v = tone(v, light);
        out = out << 8 | uint32_t(std::lround(255 * (v <= .0031308f ? v * 12.92f : 1.055f * std::pow(v, 1 / 2.4f) - .055f)));
    }
    return out;
}
float unpackFinished(uint8_t byte) {
    const float v = byte / 255.f;
    return v <= .04045f ? v / 12.92f : std::pow((v + .055f) / 1.055f, 2.4f);
}

struct Frame {
    std::vector<uint32_t> color, velocity;
    std::vector<float> depth;
    std::vector<std::array<double, 2>> moved; // In UV, from this frame to the one before.
    float rows[114][4]{};
};
using Matrix = std::array<std::array<double, 4>, 4>; // Row vectors: v * M.
Matrix operator*(const Matrix& a, const Matrix& b) {
    Matrix out{};
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 4; ++j)
            for (int k = 0; k < 4; ++k) out[i][j] += a[i][k] * b[k][j];
    return out;
}
Frame draw(const Scene& now, const Scene& before, VkExtent2D image, VkRect2D rect, uint32_t phase, bool finished) {
    const auto pack = [&](const Color& c) { return finished ? packFinished(c, now.light) : packColor(c); };
    const auto [offset, size] = rect;
    const double jx = 2 * jitters[phase % 8][0] / size.width, jy = -2 * jitters[phase % 8][1] / size.height;
    Frame f;
    const size_t pixels = size_t(image.width) * image.height;
    f.color.assign(pixels, pack({50, 0, 50})); // Outside of the rendered part there is rubbish.
    f.velocity.assign(pixels, 0xffffffff);
    f.depth.assign(pixels, .5f);
    f.moved.resize(size_t(size.width) * size.height);
    rowsInParallel(size.height, [&](uint32_t y) {
        for (uint32_t x = 0; x < size.width; ++x) {
            const double sx = (x + .5) / size.width * 2 - 1 - jx, sy = 1 - (y + .5) / size.height * 2 - jy;
            const Hit hit = now.look(sx, sy);
            const size_t i = size_t(y + offset.y) * image.width + x + offset.x;
            f.color[i] = pack(hit.color);
            f.depth[i] = hit.depth ? float(nearPlane / hit.depth) : 0;
            Vec point = hit.point;
            if (!hit.depth) { // The sky turns with the camera only.
                const Vec ray = now.camera.toWorld({sx / now.camera.scaleX, sy / now.camera.scaleY, 1});
                point = {before.camera.at.x + ray.x, before.camera.at.y + ray.y, before.camera.at.z + ray.z};
            }
            if (hit.board) point.x += before.board - now.board;
            const auto old = before.camera.project(point);
            const double vx = sx - old[0], vy = sy - old[1];
            f.moved[size_t(y) * size.width + x] = {-vx / 2, vy / 2};
            const auto encode = [](double v) { return uint32_t(std::lround((v * .2495 + 32767. / 65535) * 65535)); };
            f.velocity[i] = hit.board ? encode(vx) | encode(vy) << 16 : 0;
        }
    });
    // View to clip, without jitter, and back.
    const double ax = now.camera.scaleX, ay = now.camera.scaleY;
    const Matrix project{{{before.camera.scaleX, 0, 0, 0}, {0, before.camera.scaleY, 0, 0}, {0, 0, 0, 1}, {0, 0, nearPlane, 0}}};
    const Matrix unproject{{{1 / ax, 0, 0, 0}, {0, 1 / ay, 0, 0}, {0, 0, 0, 1 / nearPlane}, {0, 0, 1, 0}}};
    Matrix views{}; // This frame's view space to that of the frame before.
    const Vec axes[]{{1, 0, 0}, {0, 1, 0}, {0, 0, 1}};
    for (int i = 0; i < 3; ++i) {
        const Vec world = now.camera.toWorld(axes[i]);
        const Vec v = before.camera.toView({world.x + before.camera.at.x, world.y + before.camera.at.y, world.z + before.camera.at.z});
        views[i] = {v.x, v.y, v.z, 0};
    }
    const Vec start = before.camera.toView(now.camera.at);
    views[3] = {start.x, start.y, start.z, 1};
    const Matrix toBefore = unproject * views * project;
    const Matrix projection{{{ax, 0, 0, 0}, {0, ay, 0, 0}, {jx, jy, 0, 1}, {0, 0, nearPlane, 0}}};
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 4; ++j) f.rows[24 + i][j] = float(projection[i][j]), f.rows[110 + i][j] = float(toBefore[i][j]);
    return f;
}

// ---- Vulkan.
struct Buffer { VkBuffer buffer{}; VkDeviceMemory memory{}; std::byte* data{}; };
struct Image { gravel::Picture picture{}; VkDeviceMemory memory{}; };
constexpr VkImageLayout depthLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL, readLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                        targetLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
constexpr VkExtent3D deep(VkExtent2D e) { return {e.width, e.height, 1}; }
constexpr uint32_t mark = 0x3c003c00; // Two halves of 1. What the target holds before.

constexpr uint32_t inFlight = 3; // Frames that the GPU may be behind, as with UE.

struct Lab {
    check::Gpu& gpu;
    VkCommandPool pool{};
    VkCommandBuffer buffers[inFlight]{}, cb{};
    VkFence fences[inFlight]{};
    uint32_t slot{};
    VkQueryPool clock{};

    explicit Lab(check::Gpu& g) : gpu(g) {
        const VkCommandPoolCreateInfo pools{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, nullptr, VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT, gpu.family};
        require(vkCreateCommandPool(gpu.device, &pools, nullptr, &pool), "vkCreateCommandPool");
        const VkCommandBufferAllocateInfo info{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, nullptr, pool, VK_COMMAND_BUFFER_LEVEL_PRIMARY, inFlight};
        require(vkAllocateCommandBuffers(gpu.device, &info, buffers), "vkAllocateCommandBuffers");
        const VkFenceCreateInfo done{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO, nullptr, VK_FENCE_CREATE_SIGNALED_BIT};
        for (auto& fence : fences) require(vkCreateFence(gpu.device, &done, nullptr, &fence), "vkCreateFence");
        const VkQueryPoolCreateInfo queries{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO, nullptr, 0, VK_QUERY_TYPE_TIMESTAMP, 3};
        require(vkCreateQueryPool(gpu.device, &queries, nullptr, &clock), "vkCreateQueryPool");
    }
    ~Lab() {
        vkDestroyQueryPool(gpu.device, clock, nullptr);
        for (auto fence : fences) vkDestroyFence(gpu.device, fence, nullptr);
        vkDestroyCommandPool(gpu.device, pool, nullptr);
    }
    VkDeviceMemory allocate(const VkMemoryRequirements& need, VkMemoryPropertyFlags wanted) const {
        VkPhysicalDeviceMemoryProperties memory;
        vkGetPhysicalDeviceMemoryProperties(gpu.physical, &memory);
        VkMemoryAllocateInfo info{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, need.size, 0};
        while (!(need.memoryTypeBits >> info.memoryTypeIndex & 1) || (memory.memoryTypes[info.memoryTypeIndex].propertyFlags & wanted) != wanted)
            require(++info.memoryTypeIndex < memory.memoryTypeCount, "find a memory type");
        VkDeviceMemory out;
        require(vkAllocateMemory(gpu.device, &info, nullptr, &out), "vkAllocateMemory");
        return out;
    }
    Buffer buffer(VkDeviceSize bytes) const {
        Buffer out;
        const VkBufferCreateInfo info{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, nullptr, 0, bytes,
                                      VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT};
        require(vkCreateBuffer(gpu.device, &info, nullptr, &out.buffer), "vkCreateBuffer");
        VkMemoryRequirements need;
        vkGetBufferMemoryRequirements(gpu.device, out.buffer, &need);
        out.memory = allocate(need, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT);
        require(vkBindBufferMemory(gpu.device, out.buffer, out.memory, 0), "vkBindBufferMemory");
        void* data;
        require(vkMapMemory(gpu.device, out.memory, 0, VK_WHOLE_SIZE, 0, &data), "vkMapMemory");
        out.data = static_cast<std::byte*>(data);
        return out;
    }
    // With the usages UE's have, so without storage for the target.
    Image image(VkExtent2D size, VkFormat format, VkImageUsageFlags usage, VkImageAspectFlags aspect, VkImageLayout layout) const {
        Image out;
        VkImageCreateInfo info{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO, nullptr, 0, VK_IMAGE_TYPE_2D, format, deep(size), 1, 1, VK_SAMPLE_COUNT_1_BIT};
        info.usage = usage | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
        VkImage handle;
        require(vkCreateImage(gpu.device, &info, nullptr, &handle), "vkCreateImage");
        VkMemoryRequirements need;
        vkGetImageMemoryRequirements(gpu.device, handle, &need);
        out.memory = allocate(need, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        require(vkBindImageMemory(gpu.device, handle, out.memory, 0), "vkBindImageMemory");
        const VkImageViewCreateInfo views{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO, nullptr, 0, handle, VK_IMAGE_VIEW_TYPE_2D, format, {}, {aspect, 0, 1, 0, 1}};
        VkImageView view;
        require(vkCreateImageView(gpu.device, &views, nullptr, &view), "vkCreateImageView");
        out.picture = {handle, view, format, size, layout};
        return out;
    }
    void destroy(Buffer& b) const {
        vkDestroyBuffer(gpu.device, b.buffer, nullptr);
        vkFreeMemory(gpu.device, b.memory, nullptr);
    }
    void destroy(Image& i) const {
        vkDestroyImageView(gpu.device, i.picture.view, nullptr);
        vkDestroyImage(gpu.device, i.picture.image, nullptr);
        vkFreeMemory(gpu.device, i.memory, nullptr);
    }
    void turn(VkImage image, VkImageAspectFlags aspect, VkImageLayout from, VkImageLayout to, VkPipelineStageFlags before, VkAccessFlags wrote,
              VkPipelineStageFlags after, VkAccessFlags uses) const {
        const VkImageMemoryBarrier b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr, wrote, uses, from, to,
                                     VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, image, {aspect, 0, 1, 0, 1}};
        vkCmdPipelineBarrier(cb, before, after, 0, 0, nullptr, 0, nullptr, 1, &b);
    }
    void wait() const { require(vkWaitForFences(gpu.device, inFlight, fences, VK_TRUE, 10'000'000'000), "the GPU to finish in 10 s"); }
    template <class F> void frame(F&& record) {
        slot = (slot + 1) % inFlight;
        cb = buffers[slot];
        require(vkWaitForFences(gpu.device, 1, &fences[slot], VK_TRUE, 10'000'000'000), "the GPU to finish in 10 s");
        vkResetFences(gpu.device, 1, &fences[slot]);
        const VkCommandBufferBeginInfo begin{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr, VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT};
        require(vkBeginCommandBuffer(cb, &begin), "vkBeginCommandBuffer");
        record();
        require(vkEndCommandBuffer(cb), "vkEndCommandBuffer");
        VkSubmitInfo info{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        info.commandBufferCount = 1;
        info.pCommandBuffers = &cb;
        require(gravel::submit(gpu.queue, 1, &info, fences[slot]), "submit");
        require(gravel::framePresented(gpu.queue), "framePresented");
    }
};

// The images of one size, and what the library made of the last frame.
struct Rig {
    Lab& lab;
    VkExtent2D size;
    VkRect2D rect;
    VkExtent2D output; // Of the back buffer. Zero at 100 %, where the target is UE's TAA output.
    bool finished = output.width;
    VkExtent2D shown = finished ? output : rect.extent, targetSize = finished ? output : size;
    size_t pixels = size_t(size.width) * size.height, inner = size_t(rect.extent.width) * rect.extent.height;
    size_t targetBytes = size_t(targetSize.width) * targetSize.height * (finished ? 4 : 8);
    Image color, depth, velocity, target;
    Buffer view[inFlight], up[inFlight], down;

    Rig(Lab& l, VkExtent2D s, VkRect2D r, VkExtent2D o = {}) : lab(l), size(s), rect(r), output(o) {
        color = lab.image(size, finished ? VK_FORMAT_B8G8R8A8_UNORM : VK_FORMAT_B10G11R11_UFLOAT_PACK32, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT, VK_IMAGE_ASPECT_COLOR_BIT, readLayout);
        depth = lab.image(size, VK_FORMAT_D32_SFLOAT_S8_UINT, VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT, VK_IMAGE_ASPECT_DEPTH_BIT, depthLayout);
        velocity = lab.image(size, VK_FORMAT_R16G16_UNORM, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT, VK_IMAGE_ASPECT_COLOR_BIT, readLayout);
        target = lab.image(targetSize, finished ? VK_FORMAT_B8G8R8A8_UNORM : VK_FORMAT_R16G16B16A16_SFLOAT, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT, VK_IMAGE_ASPECT_COLOR_BIT, targetLayout);
        for (auto& b : view) b = lab.buffer(sizeof Frame::rows);
        for (auto& b : up) b = lab.buffer(pixels * 12);
        down = lab.buffer(targetBytes + inner * 8);
        std::fill_n(reinterpret_cast<uint32_t*>(down.data), targetBytes / 4, mark);
        lab.frame([&] {
            lab.turn(target.picture.image, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                     VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, 0, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT);
            const VkBufferImageCopy all{0, 0, 0, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, {}, deep(targetSize)};
            vkCmdCopyBufferToImage(lab.cb, down.buffer, target.picture.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &all);
            lab.turn(target.picture.image, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, targetLayout, VK_PIPELINE_STAGE_TRANSFER_BIT,
                     VK_ACCESS_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT);
        });
        lab.wait();
    }
    ~Rig() {
        gravel::waitIdle(lab.gpu.device);
        for (auto* i : {&color, &depth, &velocity, &target}) lab.destroy(*i);
        for (auto* list : {view, up})
            for (uint32_t i = 0; i < inFlight; ++i) lab.destroy(list[i]);
        lab.destroy(down);
    }

    // The barriers behind the copies are those of UE: nothing for compute shaders.
    void upload(const Frame& f) {
        const auto& from = up[lab.slot];
        std::memcpy(view[lab.slot].data, f.rows, sizeof f.rows);
        std::memcpy(from.data, f.color.data(), pixels * 4);
        std::memcpy(from.data + pixels * 4, f.velocity.data(), pixels * 4);
        std::memcpy(from.data + pixels * 8, f.depth.data(), pixels * 4);
        const struct { const Image& image; VkImageAspectFlags aspect, all; } list[]{
            {color, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_ASPECT_COLOR_BIT},
            {velocity, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_ASPECT_COLOR_BIT},
            {depth, VK_IMAGE_ASPECT_DEPTH_BIT, VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT}};
        VkDeviceSize at = 0;
        for (const auto& [image, aspect, all] : list) {
            const auto& p = image.picture;
            lab.turn(p.image, all, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0,
                     VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT);
            const VkBufferImageCopy region{at, 0, 0, {aspect, 0, 0, 1}, {}, deep(size)};
            vkCmdCopyBufferToImage(lab.cb, from.buffer, p.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &region);
            lab.turn(p.image, all, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, p.layout, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
                     VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT);
            at += pixels * 4;
        }
    }
    bool prepare(const Frame& f, bool cut, gravel::Prepared& out) {
        const gravel::SceneInputs in{depth.picture, velocity.picture, {view[lab.slot].buffer, 0, sizeof f.rows}, f.rows[0], rect, cut};
        return gravel::prepare(lab.cb, in, out);
    }
    bool record(Scaler scaler, const gravel::Prepared& prepared) {
        return gravel::upscaler::record(lab.cb, scaler, prepared, color.picture, rect, target.picture, finished);
    }
    void download(const gravel::Prepared& prepared) {
        const auto read = [&](VkImage image, VkImageLayout layout, VkExtent2D extent, VkDeviceSize at) {
            lab.turn(image, VK_IMAGE_ASPECT_COLOR_BIT, layout, layout, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_ACCESS_MEMORY_WRITE_BIT,
                     VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT);
            const VkBufferImageCopy region{at, 0, 0, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, {}, deep(extent)};
            vkCmdCopyImageToBuffer(lab.cb, image, layout, down.buffer, 1, &region);
        };
        read(prepared.motion.image, prepared.motion.layout, rect.extent, targetBytes);
        read(prepared.depth.image, prepared.depth.layout, rect.extent, targetBytes + inner * 4);
        const auto image = target.picture.image;
        lab.turn(image, VK_IMAGE_ASPECT_COLOR_BIT, targetLayout, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
                 VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_READ_BIT);
        read(image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, targetSize, 0);
        lab.turn(image, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, targetLayout, VK_PIPELINE_STAGE_TRANSFER_BIT, 0,
                 VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT);
        const VkMemoryBarrier host{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr, VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_HOST_READ_BIT};
        vkCmdPipelineBarrier(lab.cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &host, 0, nullptr, 0, nullptr);
    }
    Color result(uint32_t x, uint32_t y, float light) const {
        if (finished) {
            const auto* v = reinterpret_cast<const uint8_t*>(down.data) + (size_t(y) * output.width + x) * 4;
            return {unpackFinished(v[2]), unpackFinished(v[1]), unpackFinished(v[0])};
        }
        _Float16 v[4];
        std::memcpy(v, down.data + (size_t(y + rect.offset.y) * size.width + x + rect.offset.x) * 8, 8);
        return {tone(float(v[0]), light), tone(float(v[1]), light), tone(float(v[2]), light)};
    }
};

enum class Fault { None, Jitter, Motion }; // Given to the upscaler on purpose, to see that the check notices.
struct Test {
    Scaler scaler;
    bool moving{};
    float light = 1;
    Fault fault{};
    uint32_t frames = 32, cutAt = ~0u, breakAt = ~0u; // From breakAt on, FSR 4 cannot work.
};
struct Score { // In dB after a simple tone curve. The first two against the scene with 64 samples per pixel.
    double raw, upscaled; // Raw: one sample per rendered pixel, enlarged with a linear filter.
    double steady; // The last picture against the one before.
};

// Stands between FSR 4 and the driver.
bool fsr4Broken = false;
VKAPI_ATTR VkResult VKAPI_CALL makePipelines(VkDevice d, VkPipelineCache cache, uint32_t n, const VkComputePipelineCreateInfo* info,
                                             const VkAllocationCallbacks* a, VkPipeline* out) {
    return fsr4Broken ? VK_ERROR_OUT_OF_DEVICE_MEMORY : vkCreateComputePipelines(d, cache, n, info, a, out);
}
VKAPI_ATTR VkResult VKAPI_CALL makeSets(VkDevice d, const VkDescriptorSetAllocateInfo* info, VkDescriptorSet* out) {
    return fsr4Broken ? VK_ERROR_OUT_OF_POOL_MEMORY : vkAllocateDescriptorSets(d, info, out);
}
PFN_vkVoidFunction VKAPI_PTR breakable(VkDevice d, const char* name) {
    if (!std::strcmp(name, "vkCreateComputePipelines")) return PFN_vkVoidFunction(makePipelines);
    if (!std::strcmp(name, "vkAllocateDescriptorSets")) return PFN_vkVoidFunction(makeSets);
    return vkGetDeviceProcAddr(d, name);
}

Scene stateAt(const Rig& rig, const Test& t, double frame) {
    return sceneAt(frame + (t.cutAt != ~0u && frame < t.cutAt ? 400 : 0), rig.shown, t.moving, t.light);
}
// One frame as the bridge records it. Returns what UE drew.
Frame step(Rig& rig, const Test& t, uint32_t i, bool download) {
    const bool cut = i == 0 || i == t.cutAt;
    fsr4Broken = i >= t.breakAt;
    const auto f = draw(stateAt(rig, t, i), stateAt(rig, t, cut ? i : i - 1.), rig.size, rig.rect, i, rig.finished);
    rig.lab.frame([&] {
        rig.upload(f);
        if (t.fault == Fault::Motion)
            for (int r = 0; r < 4; ++r)
                for (int c = 0; c < 4; ++c) reinterpret_cast<float*>(rig.view[rig.lab.slot].data)[(110 + r) * 4 + c] = r == c;
        gravel::Prepared prepared;
        require(rig.prepare(f, cut, prepared), "prepare");
        auto given = prepared;
        if (t.fault == Fault::Jitter) given.jitterX *= -1, given.jitterY *= -1;
        require(rig.record(t.scaler, given), "record");
        if (download) rig.download(prepared);
    });
    return f;
}

Score run(Rig& rig, const Test& t) {
    const auto size = rig.rect.extent, shown = rig.shown;
    Frame f;
    std::vector<Color> before;
    for (uint32_t i = 0; i < t.frames; ++i) {
        f = step(rig, t, i, i + 2 >= t.frames);
        if (i + 2 != t.frames) continue;
        rig.lab.wait();
        for (uint32_t y = 0; y < shown.height; ++y)
            for (uint32_t x = 0; x < shown.width; ++x) before.push_back(rig.result(x, y, t.light));
    }
    rig.lab.wait();
    fsr4Broken = false;
    if (t.fault != Fault::Motion) {
        double worst = 0, deepest = 0;
        for (size_t i = 0; i < rig.inner; ++i) {
            _Float16 v[2];
            std::memcpy(v, rig.down.data + rig.targetBytes + i * 4, 4);
            float z;
            std::memcpy(&z, rig.down.data + rig.targetBytes + rig.inner * 4 + i * 4, 4);
            const size_t x = i % size.width + rig.rect.offset.x, y = i / size.width + rig.rect.offset.y;
            worst = std::max({worst, std::abs(double(v[0]) - f.moved[i][0]), std::abs(double(v[1]) - f.moved[i][1])});
            deepest = std::max(deepest, std::abs(double(z) - (1. - f.depth[y * rig.size.width + x])));
        }
        std::printf("  motion off by at most %.6f, depth by %.7f\n", worst, deepest);
        require(worst < .001, "motion within a thousandth of the screen");
        require(deepest < 1e-6, "depth");
    }
    for (uint32_t y = 0; !rig.finished && y < rig.size.height; ++y)
        for (uint32_t x = 0; x < rig.size.width; ++x) {
            const uint32_t left = x - rig.rect.offset.x, top = y - rig.rect.offset.y;
            uint32_t v;
            std::memcpy(&v, rig.down.data + (size_t(y) * rig.size.width + x) * 8, 4);
            if (left >= size.width || top >= size.height) require(v == mark, "nothing written outside of the rendered part");
        }
    const Scene last = stateAt(rig, t, t.frames - 1);
    const auto look = [&](double x, double y) { // Position on the screen in 0..1, y down.
        auto c = last.look(x * 2 - 1, 1 - y * 2).color;
        for (float& v : c) v = tone(v, t.light);
        return c;
    };
    std::vector<Color> samples(rig.inner);
    rowsInParallel(size.height, [&](uint32_t y) {
        for (uint32_t x = 0; x < size.width; ++x) samples[size_t(y) * size.width + x] = look((x + .5) / size.width, (y + .5) / size.height);
    });
    const auto enlarged = [&](uint32_t x, uint32_t y, int k) {
        const double u = std::clamp((x + .5) * size.width / shown.width - .5, 0., size.width - 1.);
        const double v = std::clamp((y + .5) * size.height / shown.height - .5, 0., size.height - 1.);
        const size_t left = size_t(u), top = size_t(v), right = std::min<size_t>(left + 1, size.width - 1), low = std::min<size_t>(top + 1, size.height - 1);
        const auto at = [&](size_t column, size_t row) { return double(samples[row * size.width + column][k]); };
        return std::lerp(std::lerp(at(left, top), at(right, top), u - double(left)), std::lerp(at(left, low), at(right, low), u - double(left)), v - double(top));
    };
    std::vector<double> raw(shown.height), upscaled(shown.height), change(shown.height);
    rowsInParallel(shown.height, [&](uint32_t y) {
        for (uint32_t x = 0; x < shown.width; ++x) {
            double sum[3]{};
            for (int s = 0; s < 64; ++s) {
                const auto c = look((x + (s % 8 + .5) / 8) / shown.width, (y + (s / 8 + .5) / 8) / shown.height);
                for (int k = 0; k < 3; ++k) sum[k] += c[k] / 64;
            }
            const auto out = rig.result(x, y, t.light);
            for (int k = 0; k < 3; ++k) {
                raw[y] += std::pow(enlarged(x, y, k) - sum[k], 2);
                upscaled[y] += std::pow(out[k] - sum[k], 2);
                change[y] += std::pow(out[k] - before[size_t(y) * shown.width + x][k], 2);
            }
        }
    });
    const auto decibel = [&](const std::vector<double>& rows) {
        double sum = 0;
        for (double r : rows) sum += r;
        require(std::isfinite(sum), "a picture without NaN");
        return -10 * std::log10(std::max(sum, 1e-9) / shown.width / shown.height / 3);
    };
    return {decibel(raw), decibel(upscaled), decibel(change)};
}

// AMD's own FSR 4 shaders write three values to images with four, and 32-bit floats to one with 8 bits. Its DLL runs them
// like this too, so these are not counted. FSR 3 and our shaders run first, before repeated messages are left out.
VkDebugUtilsMessengerEXT ignoreAmd(VkInstance instance) {
    const VkDebugUtilsMessengerCreateInfoEXT info{
        VK_STRUCTURE_TYPE_DEBUG_UTILS_MESSENGER_CREATE_INFO_EXT, nullptr, 0,
        VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT | VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT,
        VK_DEBUG_UTILS_MESSAGE_TYPE_VALIDATION_BIT_EXT,
        [](VkDebugUtilsMessageSeverityFlagBitsEXT, VkDebugUtilsMessageTypeFlagsEXT, const VkDebugUtilsMessengerCallbackDataEXT* data, void*) -> VkBool32 {
            const std::string_view text = data->pMessage;
            for (const char* name : {"\"rw_reprojected_color\"", "\"rw_mlsr_output_color\"", "\"rw_history_color\"", "\"rw_recurrent_0\""})
                if (text.find(name) != text.npos) {
                    --check::messages;
                    break;
                }
            return VK_FALSE;
        }};
    VkDebugUtilsMessengerEXT out;
    require(PFN_vkCreateDebugUtilsMessengerEXT(vkGetInstanceProcAddr(instance, "vkCreateDebugUtilsMessengerEXT"))(instance, &info, nullptr, &out),
            "vkCreateDebugUtilsMessengerEXT");
    return out;
}

constexpr struct { Scaler scaler; const char* name; } scalers[]{{Scaler::Fsr3, "FSR 3"}, {Scaler::Fsr4, "FSR 4"}, {Scaler::Fsr4Lite, "FSR 4 Lite"}};

void time(Lab& lab, VkExtent2D output, uint32_t percent) {
    VkPhysicalDeviceProperties properties;
    vkGetPhysicalDeviceProperties(lab.gpu.physical, &properties);
    const VkExtent2D size{output.width * percent / 100, output.height * percent / 100};
    Rig rig(lab, size, {{}, size}, percent < 100 ? output : VkExtent2D{});
    const auto scene = sceneAt(0, output, false, 1);
    const auto f = draw(scene, scene, size, rig.rect, 0, rig.finished);
    for (const auto& [scaler, name] : scalers) {
        std::vector<double> inputs, all;
        double first = 0;
        for (int i = 0; i < 40; ++i) {
            lab.frame([&] {
                rig.upload(f);
                vkCmdResetQueryPool(lab.cb, lab.clock, 0, 3);
                const auto stamp = [&](uint32_t n) { vkCmdWriteTimestamp(lab.cb, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, lab.clock, n); };
                stamp(0);
                gravel::Prepared prepared;
                require(rig.prepare(f, false, prepared), "prepare");
                stamp(1);
                const auto start = std::chrono::steady_clock::now();
                require(rig.record(scaler, prepared), "record");
                if (!i) first = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
                stamp(2);
            });
            lab.wait();
            uint64_t at[3];
            require(vkGetQueryPoolResults(lab.gpu.device, lab.clock, 0, 3, sizeof at, at, 8, VK_QUERY_RESULT_64_BIT), "timestamps");
            if (i < 10) continue;
            inputs.push_back(double(at[1] - at[0]) * properties.limits.timestampPeriod / 1e6);
            all.push_back(double(at[2] - at[0]) * properties.limits.timestampPeriod / 1e6);
        }
        for (auto* v : {&inputs, &all}) std::ranges::sort(*v);
        std::printf("%s, %ux%u to %ux%u: %.2f ms on the GPU, of which inputs %.2f ms (median of 30). First call: %.0f ms on the CPU\n",
                    name, size.width, size.height, output.width, output.height, all[15], inputs[15], first);
    }
}
} // namespace

int main(int argc, char** argv) {
    check::Gpu gpu;
    const auto amd = ignoreAmd(gpu.instance);
    {
        Lab lab(gpu);
        if (argc > 1 && std::string_view(argv[1]) == "time") {
            const auto output = argc > 3 ? VkExtent2D{uint32_t(std::atoi(argv[2])), uint32_t(std::atoi(argv[3]))} : VkExtent2D{3840, 2160};
            for (uint32_t percent : {100, 67, 50}) time(lab, output, percent);
        } else {
            const auto test = [](Rig& rig, const char* what, const char* name, const Test& t) {
                const auto s = run(rig, t);
                std::printf("%s, %s: %.2f dB, without it %.2f dB, against the frame before %.2f dB\n", name, what, s.upscaled, s.raw, s.steady);
                std::fflush(stdout);
                return s;
            };
            {
                Rig rig(lab, {640, 360}, {{}, {640, 360}});
                for (const auto& [scaler, name] : scalers) {
                    const auto still = test(rig, "still", name, {scaler}), moving = test(rig, "moving", name, {scaler, true});
                    require(still.upscaled > still.raw + 3, "a still picture gets clearly better");
                    require(still.steady > 40, "a still picture comes to rest");
                    require(moving.upscaled > moving.raw, "a moving picture gets better");
                    require(test(rig, "still, wrong jitter", name, {scaler, false, 1, Fault::Jitter}).upscaled < still.upscaled - 1, "the check sees wrong jitter");
                    require(test(rig, "moving, no camera motion", name, {scaler, true, 1, Fault::Motion}).upscaled < moving.upscaled - .5, "the check sees wrong motion");
                    const auto cut = test(rig, "two frames after a cut", name, {scaler, true, 1, Fault::None, 22, 20});
                    require(cut.upscaled > cut.raw - 2, "nothing of the scene before a cut stays");
                    for (float light : {.05f, 20.f}) test(rig, light < 1 ? "still, dark" : "still, bright", name, {scaler, false, light});
                }
            }
            // UE rounds its images up to multiples of four, 1366 to 1368 for example.
            Rig part(lab, {656, 368}, {{8, 4}, {638, 360}});
            for (const auto& [scaler, name] : scalers) {
                const auto s = test(part, "moving, a part of the image", name, {scaler, true});
                require(s.upscaled > s.raw, "a part of the image gets better");
            }
            Rig odd(lab, {640, 360}, {{}, {639, 359}});
            const auto s = test(odd, "moving, an odd size", "FSR 3 for FSR 4", {Scaler::Fsr4, true});
            require(s.upscaled > s.raw, "an odd size gets better");

            // Below 100 %, also with an odd size and a part of the image: 427 in 428.
            Rig quality(lab, {428, 240}, {{}, {427, 240}}, {640, 360}), performance(lab, {640, 360}, {{}, {640, 360}}, {1280, 720});
            for (Rig* rig : {&quality, &performance})
                for (const auto& [scaler, name] : scalers) {
                    const std::string at = rig == &quality ? " at 67 %" : " at 50 %";
                    const auto still = test(*rig, ("still" + at).c_str(), name, {scaler}), moving = test(*rig, ("moving" + at).c_str(), name, {scaler, true});
                    require(still.upscaled > still.raw + 1, "a still picture gets clearly better");
                    require(still.steady > 40, "a still picture comes to rest");
                    require(moving.upscaled > moving.raw, "a moving picture gets better");
                    require(test(*rig, ("still, wrong jitter" + at).c_str(), name, {scaler, false, 1, Fault::Jitter}).upscaled < still.upscaled - .5, "the check sees wrong jitter");
                }

            // Sizes and upscalers change while the GPU still works on the frames before.
            Rig native(lab, {640, 360}, {{}, {640, 360}});
            for (uint32_t i = 0; i < 27; ++i) {
                Rig& rig = *std::array{&native, &quality, &performance}[i % 3];
                for (uint32_t frame = 0; frame < 2; ++frame) step(rig, {scalers[i / 3 % 3].scaler}, frame, false);
            }
            const auto after = test(performance, "still at 50 %, after 27 changes", "FSR 4", {Scaler::Fsr4});
            require(after.upscaled > after.raw + 1, "changes leave nothing behind");

            // UE's own picture must stay when there is nothing to do.
            lab.frame([&] {
                const auto scene = sceneAt(0, {640, 360}, false, 1);
                const auto f = draw(scene, scene, native.size, native.rect, 0, false);
                native.upload(f);
                gravel::Prepared prepared;
                require(native.prepare(f, true, prepared), "prepare");
                require(!native.record(Scaler::Off, prepared), "nothing recorded without an upscaler");
                require(!quality.record(Scaler::Fsr3, prepared), "nothing recorded with the inputs of another size");
            });

            // FSR 4 fails when it is created, then in the middle of a game. FSR 3 gives a clearly different score for the still picture.
            const auto restart = [&] {
                gravel::waitIdle(gpu.device);
                gravel::upscaler::close();
            };
            auto& functions = const_cast<sotr::Device&>(gravel::device()).deviceProc;
            const auto real = std::exchange(functions, breakable);
            restart();
            const auto fsr3 = test(native, "still", "FSR 3", {Scaler::Fsr3});
            const auto fallback = [&](const char* what, uint32_t breakAt, uint32_t frames) {
                restart();
                const auto s = test(native, what, "FSR 4", {.scaler = Scaler::Fsr4, .frames = frames, .breakAt = breakAt});
                require(std::abs(s.upscaled - fsr3.upscaled) < .5, "FSR 3 took over");
            };
            fallback("still, not created", 0, 32);
            fallback("still, breaks after 8 frames", 8, 40);
            functions = real;
            restart();
            const auto again = test(native, "still, works again", "FSR 4", {Scaler::Fsr4});
            require(std::abs(again.upscaled - fsr3.upscaled) > 1, "FSR 4 and FSR 3 can be told apart");
        }
        gravel::waitIdle(gpu.device);
    }
    PFN_vkDestroyDebugUtilsMessengerEXT(vkGetInstanceProcAddr(gpu.instance, "vkDestroyDebugUtilsMessengerEXT"))(gpu.instance, amd, nullptr);
    if (const int bad = gpu.finish()) return bad;
    std::puts("upscale: ok");
}
