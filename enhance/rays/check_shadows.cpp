#include "check_boxes.hpp"

// The sun's contact shadows against rays that the CPU sends into the same boxes, in a mask with UE's format and layout.
// Only its blue channel may change, and only towards dark. With an argument, writes the pictures there as PGM.
namespace {
constexpr float reach = 200; // As in rays_sun.glsl.
constexpr float mask[4]{0.8f, 0.6f, 0.9f, 0.4f}; // Red, green, blue, alpha before.
struct Shadows {
    Boxes& boxes;
    World& world = boxes.world;
    Buffer readback;
    Target target;
    float toSun[3]{};

    Shadows(Boxes& boxes, VkExtent2D size)
        : boxes(boxes), readback(boxes.world.gpu, 4 * size.width * size.height, VK_BUFFER_USAGE_TRANSFER_DST_BIT, true),
          target(boxes.world.gpu, size, VK_FORMAT_B8G8R8A8_UNORM, VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT |
                                                                      VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT) {
        world.after = [this] { shade(); };
    }
    void shade() {
        constexpr auto read = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL; // As UE leaves it for the light.
        boxes.fill(target, {{mask[0], mask[1], mask[2], mask[3]}}, read);
        auto picture = target.picture;
        picture.layout = read;
        require(gravel::rays::shadows(world.cmd, world.targets[5].picture, picture, toSun, world.rect), "shadows");
        boxes.read(target, read, readback);
    }
    void destroy() {
        world.after = [] {};
        readback.destroy(world.gpu.device);
        target.destroy(world.gpu.device);
    }
};
} // namespace

int main(int count, char** arguments) {
    setenv("GRAVEL_PROFILE", "1", 1);
    const char* folder = count > 1 ? arguments[1] : nullptr;
    int wrong = 0;
    const auto expect = [&](bool good, const char* what) {
        if (!good) ++wrong, std::fprintf(stderr, "WRONG: %s\n", what);
    };
    check::Gpu gpu(true);
    World world(gpu);
    world.resize({1940, 1100}, {{9, 5}, {1919, 1080}});
    Boxes boxes(world);
    Shadows shadows(boxes, {1940, 1100});
    // Pixels whose light is wrong by more than a step of the falloff, as parts of all and of those in shadow.
    const auto test = [&](const char* name, const Step& step, Vec sun) {
        const float length = std::sqrt(sun.x * sun.x + sun.y * sun.y + sun.z * sun.z);
        const Vec to = sun * (1 / length);
        shadows.toSun[0] = to.x, shadows.toSun[1] = to.y, shadows.toSun[2] = to.z;
        boxes.draw(step);
        require(gravel::waitIdle(gpu.device), "waitIdle");
        const auto* seen = static_cast<const uint8_t*>(shadows.readback.memory.map);
        const auto size = shadows.target.picture.size;
        const auto rect = world.rect;
        const auto all = Boxes::solids(step.car);
        const uint8_t before[4]{uint8_t(mask[2] * 255 + 0.5f), uint8_t(mask[1] * 255 + 0.5f), uint8_t(mask[0] * 255 + 0.5f), uint8_t(mask[3] * 255 + 0.5f)};
        long pixels = 0, dark = 0, off = 0, touched = 0, lighter = 0;
        std::vector<uint8_t> blue(size_t(size.width) * size.height);
        for (uint32_t y = 0; y < size.height; ++y) for (uint32_t x = 0; x < size.width; ++x) {
            const auto* one = seen + 4 * (size_t(y) * size.width + x);
            blue[size_t(y) * size.width + x] = one[0];
            touched += one[1] != before[1] || one[2] != before[2] || one[3] != before[3];
            lighter += one[0] > before[0];
            const int px = int(x) - rect.offset.x, py = int(y) - rect.offset.y;
            const bool part = px >= 0 && py >= 0 && px < int(rect.extent.width) && py < int(rect.extent.height);
            Vec at, normal{};
            float distance;
            if (!part || !boxes.see(step, px, py, at, normal, distance)) {
                touched += one[0] != before[0];
                continue;
            }
            if (distance > 9900) continue; // Behind that the shadow fades.
            const float facing = normal.x * to.x + normal.y * to.y + normal.z * to.z;
            const float t = facing > 0.03f ? meet(at + normal * 0.05f, to, all, reach) / reach : 1.f;
            const float fall = std::clamp((t - 0.5f) * 2, 0.f, 1.f), want = fall * fall * (3 - 2 * fall);
            const float square = float(one[0]) / float(before[0]), got = square * square;
            ++pixels;
            dark += want < 0.5f;
            off += std::abs(got - want) > 0.1f;
        }
        savePicture(folder, (std::string("sun-") + name).c_str(), size, blue.data());
        std::fprintf(stderr, "%-8s %ld of %ld pixels in contact shadow, %ld wrong (%.3f%%), %ld touched, %ld lighter\n", name, dark, pixels, off,
                     100 * double(off) / double(pixels), touched, lighter);
        expect(dark > 1000 && dark < pixels / 2, "there is a shadow, and light");
        expect(double(off) < 0.004 * double(pixels), "the shadow is where the sun does not reach");
        expect(!touched, "sky, other channels and other pixels stay as they are");
        expect(!lighter, "nothing gets lighter");
    };
    test("beside", {{{-900, -500, 260}, 0.5f, -0.22f}, 0}, {-0.449f, -0.8446f, 0.2915f}); // As in a captured race.
    test("behind", {{{-700, -60, 250}, 0.08f, -0.2f}, 0}, {-0.5f, 0.4f, 0.7f});
    test("low", {{{900, -500, 200}, 2.634f, -0.2f}, 0}, {-0.8f, 0.3f, 0.12f});

    float none[3]{};
    auto picture = shadows.target.picture;
    expect(!gravel::rays::shadows({}, world.targets[5].picture, picture, none, world.rect), "refuses a frame without a scene");
    require(gravel::waitIdle(gpu.device), "waitIdle");
    shadows.destroy();
    boxes.destroy();

    world.resize({3840, 2160}, {{}, {3840, 2160}});
    Shadows large(boxes, {3840, 2160});
    large.toSun[0] = -0.449f, large.toSun[1] = -0.8446f, large.toSun[2] = 0.2915f;
    world.begin();
    Things things(world, 200);
    things.draw(world, 240, 8);
    for (int i = 0; i < 700; ++i) {
        world.begin();
        things.draw(world, 240, 8);
    }
    using gravel::rays::Stage;
    std::fprintf(stderr, "3840x2160: contact shadows %.2f ms, structures %.2f ms\n", milliseconds(Stage::Sun) + milliseconds(Stage::Shade),
                 milliseconds(Stage::Meshes) + milliseconds(Stage::Instances));
    require(gravel::waitIdle(gpu.device), "waitIdle");
    things.destroy(gpu.device);
    large.destroy();
    world.destroy();
    const int bad = gpu.finish() || wrong;
    if (!bad) std::puts("ray traced contact shadows: ok");
    return bad;
}
