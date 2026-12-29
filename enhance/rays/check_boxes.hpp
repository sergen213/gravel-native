#pragma once
#include "check_world.hpp"

// A world of boxes whose every ray the CPU can follow: ground, a wall beside the road, and a car with air below it. Cards of
// foliage can stand in it, which the picture shows and the ray scene does not have.
namespace {
struct Solid { Vec low, high; };
Vec operator+(Vec a, Vec b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
Vec operator*(Vec a, float s) { return {a.x * s, a.y * s, a.z * s}; }
float part(const Vec& v, int axis) { return (&v.x)[axis]; }

// Distance along the ray, or nothing.
float meet(Vec from, Vec along, std::span<const Solid> solids, float limit, Vec* normal = nullptr) {
    float best = limit;
    for (const auto& s : solids) {
        float in = 0, out = best;
        int side = -1;
        for (int k = 0; k < 3 && in < out; ++k) {
            const float speed = part(along, k);
            float a = (part(s.low, k) - part(from, k)) / speed, b = (part(s.high, k) - part(from, k)) / speed;
            if (a > b) std::swap(a, b);
            if (a > in) in = a, side = k;
            out = std::min(out, b);
        }
        if (in >= out || side < 0) continue;
        best = in;
        if (normal) *normal = {side == 0 ? -std::copysign(1.f, along.x) : 0, side == 1 ? -std::copysign(1.f, along.y) : 0,
                               side == 2 ? -std::copysign(1.f, along.z) : 0};
    }
    return best;
}
struct Eye { Vec at; float yaw, pitch; };
struct Step { Eye eye; float car; }; // Where the car's middle is, along x.
struct Error {
    double sum{}, squares{};
    int count{};
    void add(double e) { sum += e, squares += e * e, ++count; }
    double mean() const { return count ? sum / count : 0; }
    double rms() const { return count ? std::sqrt(squares / count) : 0; }
};

struct Boxes {
    World& world;
    Buffer vertices, indices;
    Geometry box, card;
    bool leaves = false;
    bool fresh = true; // The frame that uploads them is still open.

    explicit Boxes(World& world)
        : world(world), vertices(world.gpu, 4096, VK_BUFFER_USAGE_VERTEX_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | traced, false),
          indices(world.gpu, 4096, VK_BUFFER_USAGE_INDEX_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | traced, false) {
        world.begin();
        Vec corners[8];
        for (int i = 0; i < 8; ++i) corners[i] = {float(i & 1), float(i >> 1 & 1), float(i >> 2)};
        const uint16_t faces[36]{0, 1, 2, 2, 1, 3, 4, 6, 5, 5, 6, 7, 0, 4, 1, 1, 4, 5, 2, 3, 6, 6, 3, 7, 0, 2, 4, 4, 2, 6, 1, 5, 3, 3, 5, 7};
        world.upload(vertices, 0, corners, sizeof(corners));
        world.upload(indices, 0, faces, sizeof(faces));
        box = {indices.handle, 0, false, {vertices.handle}, {0}, 36, 0, 0};
        Vec leaf[8];
        for (int i = 0; i < 8; ++i) leaf[i] = {corners[i].x * thin.x, corners[i].y * thin.y, corners[i].z * thin.z};
        world.upload(vertices, 1024, leaf, sizeof(leaf));
        float origins[std::size(stands)][12]{};
        for (size_t i = 0; i < std::size(stands); ++i) std::memcpy(origins[i], &stands[i], sizeof(Vec));
        world.upload(vertices, 2048, origins, sizeof(origins));
        card = {indices.handle, 0, false, {vertices.handle, {}, {}, vertices.handle}, {1024, 0, 0, 2048}, 36, 0, 0};
    }
    // On the ground beside the car, on the wall, in front of the car, and far away.
    static constexpr Vec thin{150, 3, 140}, stands[]{{-420, -200, 0}, {-200, 680, 50}, {-350, 20, 20}, {4000, 300, 0}};
    static std::vector<Solid> cards() {
        std::vector<Solid> out;
        for (const auto& at : stands) out.push_back({at, at + thin});
        return out;
    }
    static std::vector<Solid> solids(float car) {
        return {{{-9000, -9000, -50}, {30000, 9000, 0}},
                {{-9000, 700, 0}, {30000, 760, 350}},
                {{car - 200, -90, 30}, {car + 200, 90, 150}}};
    }
    void draw(const Step& step) {
        if (!std::exchange(fresh, false)) world.begin();
        world.open(step.eye.at, step.eye.yaw, step.eye.pitch);
        for (const auto& s : solids(step.car)) {
            const float rows[60]{s.high.x - s.low.x, 0, 0, 0, 0, s.high.y - s.low.y, 0, 0, 0, 0, s.high.z - s.low.z, 0, s.low.x, s.low.y, s.low.z, 1};
            world.draw(world.still, box, {{world.view, sizeof(world.view)}, {rows, 240}});
        }
        const float zero[48]{};
        if (leaves) world.draw(world.foliage, card, {{zero, 192}, {world.view, sizeof(world.view)}, {zero, 160}}, uint32_t(std::size(stands)));
        world.end();
    }
    // What the last picture shows at a pixel of its rendered part. False: the sky.
    bool see(const Step& step, int x, int y, Vec& at, Vec& normal, float& distance, bool* leaf = nullptr) const {
        const auto& v = world.view;
        const float a = ((float(x) + 0.5f) / float(world.rect.extent.width) * 2 - 1 - v[26].v[0]) / v[24].v[0];
        const float b = (1 - (float(y) + 0.5f) / float(world.rect.extent.height) * 2 - v[26].v[1]) / v[25].v[1];
        const Vec along{v[12].v[0] * a + v[13].v[0] * b + v[14].v[0], v[12].v[1] * a + v[13].v[1] * b + v[14].v[1],
                        v[12].v[2] * a + v[13].v[2] * b + v[14].v[2]};
        distance = meet(step.eye.at, along, solids(step.car), 1e6f, &normal);
        // The holes of rays_check_cutout.frag.
        const float column = (float(x + world.rect.offset.x) + 0.5f) * 0.1f;
        if (leaves && column - std::floor(column) >= 0.4f) {
            const float before = distance;
            distance = meet(step.eye.at, along, cards(), distance, &normal);
            if (leaf) *leaf = distance < before;
        }
        at = step.eye.at + along * distance;
        return distance < 1e6f;
    }
    void barrier(VkImage image, VkImageLayout from, VkImageLayout to) const {
        const VkImageMemoryBarrier b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr, VK_ACCESS_MEMORY_WRITE_BIT,
            VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT, from, to, VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED,
            image, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
        vkCmdPipelineBarrier(world.cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 0, nullptr, 0, nullptr, 1, &b);
    }
    void fill(const Target& target, VkClearColorValue value, VkImageLayout then) const {
        constexpr auto to = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
        barrier(target.picture.image, VK_IMAGE_LAYOUT_UNDEFINED, to);
        const VkImageSubresourceRange all{VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        vkCmdClearColorImage(world.cmd, target.picture.image, to, &value, 1, &all);
        barrier(target.picture.image, to, then);
    }
    void read(const Target& target, VkImageLayout now, const Buffer& into) const {
        constexpr auto from = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
        barrier(target.picture.image, now, from);
        const VkBufferImageCopy copy{0, 0, 0, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, {}, {target.picture.size.width, target.picture.size.height, 1}};
        vkCmdCopyImageToBuffer(world.cmd, target.picture.image, from, into.handle, 1, &copy);
        const VkMemoryBarrier host{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr, VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_HOST_READ_BIT};
        vkCmdPipelineBarrier(world.cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &host, 0, nullptr, 0, nullptr);
    }
    void destroy() {
        world.after = [] {};
        vertices.destroy(world.gpu.device);
        indices.destroy(world.gpu.device);
    }
};
void savePicture(const char* folder, const char* name, VkExtent2D size, const uint8_t* bytes) {
    if (!folder) return;
    std::FILE* file = std::fopen((std::string(folder) + "/" + name + ".pgm").c_str(), "wb");
    require(file, "picture file");
    std::fprintf(file, "P5 %u %u 255\n", size.width, size.height);
    std::fwrite(bytes, 1, size_t(size.width) * size.height, file);
    std::fclose(file);
}
} // namespace
