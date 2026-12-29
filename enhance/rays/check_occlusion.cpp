#include "check_boxes.hpp"

// Ray traced ambient occlusion against its exact value, which the CPU finds by sending many rays into a world of boxes.
// A car passes, the camera follows it, the picture cuts, leaves grow. Those have to keep what was in the image before, which
// is UE's own occlusion in the game. With an argument, writes the pictures there as PGM.
namespace {
constexpr float reach = 200; // As in rays_occlusion.glsl.
float exactly(Vec at, Vec normal, std::span<const Solid> solids) {
    const int up = normal.x != 0 ? 0 : normal.y != 0 ? 1 : 2;
    constexpr int steps = 24;
    float open = 0;
    for (int i = 0; i < steps; ++i) for (int k = 0; k < steps; ++k) {
        const float r = std::sqrt((float(i) + 0.5f) / steps), a = (float(k) + 0.37f) * 2 * float(M_PI) / steps;
        float along[3];
        along[up] = std::sqrt(1 - r * r) * part(normal, up);
        along[(up + 1) % 3] = r * std::cos(a);
        along[(up + 2) % 3] = r * std::sin(a);
        open += meet(at + normal * 0.05f, {along[0], along[1], along[2]}, solids, reach) / reach;
    }
    return open / (steps * steps);
}

struct Result {
    Error all, trail, under, flat, flicker;
    long leaves{}, touched{}, solid{}, left{}; // Pixels: of leaves, of them not as before; of anything else, of them as before.
};

struct Occlusion {
    Boxes& boxes;
    World& world = boxes.world;
    Buffer readback;
    Target visible;
    std::vector<uint8_t> before;
    int wrong{};

    Occlusion(Boxes& boxes, VkExtent2D size)
        : boxes(boxes), readback(boxes.world.gpu, size.width * size.height, VK_BUFFER_USAGE_TRANSFER_DST_BIT, true),
          visible(boxes.world.gpu, size, VK_FORMAT_R8_UNORM), before(size_t(size.width) * size.height) {
        world.after = [this] { occlude(); };
    }
    // After the base pass: the occlusion, and its picture for the CPU.
    void occlude() {
        constexpr auto drawn = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        boxes.fill(visible, {{0.2f}}, drawn);
        auto normals = world.targets[1].picture, target = visible.picture;
        normals.layout = target.layout = drawn;
        require(gravel::rays::occlusion(world.cmd, world.targets[5].picture, normals, world.rect, target), "occlusion");
        boxes.read(visible, drawn, readback);
    }
    // The frame just drawn against the exact value, at every seventh pixel. `last`: the camera did not move since.
    void compare(const Step& step, Result& result, bool last) {
        require(gravel::waitIdle(world.gpu.device), "waitIdle");
        const auto* seen = static_cast<const uint8_t*>(readback.memory.map);
        const auto size = visible.picture.size;
        const auto rect = world.rect;
        const auto all = Boxes::solids(step.car);
        for (uint32_t y = 0; y < size.height; ++y) for (uint32_t x = y % 7; x < size.width; x += 7) {
            const int px = int(x) - rect.offset.x, py = int(y) - rect.offset.y;
            const uint8_t value = seen[y * size.width + x];
            if (px < 0 || py < 0 || px >= int(rect.extent.width) || py >= int(rect.extent.height)) {
                if (value != 51 && !wrong++) std::fprintf(stderr, "WRONG: wrote outside the rendered part\n");
                continue;
            }
            Vec at, normal{};
            float distance;
            bool leaf = false;
            if (!boxes.see(step, px, py, at, normal, distance, &leaf)) {
                if (value != 51 && !wrong++) std::fprintf(stderr, "WRONG: the sky is not left alone\n");
                continue;
            }
            if (leaf) { // Unless it touches something solid.
                const Vec along = (at + step.eye.at * -1) * (1 / distance);
                ++result.leaves;
                result.touched += value != 51 && meet(step.eye.at, along, all, 1e6f) > 1.01f * distance;
                continue;
            }
            ++result.solid;
            result.left += value == 51;
            if (distance > 6000 || y % 3) continue;
            const float want = exactly(at, normal, all);
            const double e = value / 255.0 - want;
            result.all.add(e);
            const float from = at.x - step.car;
            if (normal.z > 0 && at.z < 1) {
                if (std::abs(from) < 200 && std::abs(at.y) < 90) result.under.add(e);
                else if (std::abs(at.y) < 300 && std::abs(from) < 2500) result.trail.add(e);
                else if (want > 0.99f) result.flat.add(e);
            }
            if (last) result.flicker.add((value - before[y * size.width + x]) / 255.0);
        }
        before.assign(seen, seen + size.width * size.height);
    }
    void save(const char* folder, const char* name) const {
        savePicture(folder, (std::string("rtao-") + name).c_str(), visible.picture.size, before.data());
    }
    void destroy() {
        world.after = [] {};
        readback.destroy(world.gpu.device);
        visible.destroy(world.gpu.device);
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
    Occlusion scene(boxes, {1940, 1100});
    const auto run = [&](const char* name, int frames, int judged, auto&& step) {
        Result r;
        for (int i = 0; i < frames; ++i) {
            const Step now = step(i);
            boxes.draw(now);
            if (i >= frames - judged) scene.compare(now, r, i > frames - judged);
        }
        scene.save(folder, name);
        std::fprintf(stderr, "%-10s error mean %+.4f rms %.4f; under the car %+.4f, %.4f; around it %+.4f, %.4f; open ground %+.4f, %.4f; flicker %.4f\n",
                     name, r.all.mean(), r.all.rms(), r.under.mean(), r.under.rms(), r.trail.mean(), r.trail.rms(), r.flat.mean(), r.flat.rms(), r.flicker.rms());
        return r;
    };
    const Eye beside{{-900, -500, 260}, 0.5f, -0.22f};
    auto r = run("still", 60, 4, [&](int) { return Step{beside, 0}; });
    expect(std::abs(r.all.mean()) < 0.02 && r.all.rms() < 0.05, "a still picture is close to the exact one");
    expect(std::abs(r.under.mean()) < 0.03 && r.flat.rms() < 0.01 && r.flicker.rms() < 0.02, "dark under the car, clean on open ground");
    // 90 metres a second at 60 frames, first past the camera, then with it.
    r = run("passing", 40, 1, [&](int i) { return Step{beside, float(i - 39) * 150}; });
    expect(std::abs(r.trail.mean()) < 0.03 && r.trail.rms() < 0.08 && std::abs(r.under.mean()) < 0.08, "nothing trails behind a car");
    r = run("following", 40, 4, [&](int i) {
        const float x = float(i) * 150;
        return Step{{{x - 700, -60, 250}, 0.08f, -0.2f}, x};
    });
    expect(std::abs(r.all.mean()) < 0.03 && r.all.rms() < 0.09 && std::abs(r.trail.mean()) < 0.03, "a camera behind the car");
    r = run("turning", 30, 2, [&](int i) { return Step{{beside.at, 0.1f + float(i) * 0.014f, -0.22f}, 0}; });
    expect(r.all.rms() < 0.08, "a camera that turns");
    r = run("cut", 1, 1, [&](int) { return Step{{{400, 500, 200}, -2.3f, -0.3f}, 0}; });
    expect(std::abs(r.all.mean()) < 0.05 && r.all.rms() < 0.15, "the first frame after a cut");
    boxes.leaves = true;
    r = run("leaves", 60, 6, [&](int) { return Step{beside, 0}; });
    std::fprintf(stderr, "leaves     %ld of %ld pixels not left alone; %ld of %ld solid ones left alone\n", r.touched, r.leaves, r.left, r.solid);
    expect(r.leaves > 1000 && r.touched * 200 < r.leaves, "leaves keep what UE has drawn");
    expect(r.left * 100 < r.solid, "solid things do not");
    expect(std::abs(r.all.mean()) < 0.03 && r.all.rms() < 0.06, "leaves do not disturb what is behind them");
    boxes.leaves = false;
    // Switched off and on again, as from the menu.
    gravel::rays::rest();
    r = run("again", 60, 4, [&](int) { return Step{beside, 0}; });
    expect(std::abs(r.all.mean()) < 0.02 && r.all.rms() < 0.05, "a new ray scene after a rest");
    wrong += scene.wrong;

    // No scene in this frame, no occlusion.
    require(gravel::framePresented(gpu.queue), "framePresented");
    expect(!gravel::rays::occlusion({}, world.targets[5].picture, world.targets[1].picture, world.rect, scene.visible.picture), "refuses an old scene");
    require(gravel::waitIdle(gpu.device), "waitIdle");
    scene.destroy();
    boxes.destroy();

    // The load of a race at 4K.
    world.resize({3840, 2160}, {{}, {3840, 2160}});
    Occlusion large(boxes, {3840, 2160});
    world.begin();
    Things things(world, 200);
    things.draw(world, 240, 8);
    double sum = 0;
    for (int i = 0; i < 700; ++i) {
        world.begin();
        things.draw(world, 240, 8);
    }
    using gravel::rays::Stage;
    for (const auto stage : {Stage::Rays, Stage::Settle, Stage::Blur, Stage::Fill}) sum += milliseconds(stage);
    std::fprintf(stderr, "3840x2160: ambient occlusion %.2f ms, structures %.2f ms\n", sum, milliseconds(Stage::Meshes) + milliseconds(Stage::Instances));
    require(gravel::waitIdle(gpu.device), "waitIdle");
    std::memcpy(large.before.data(), large.readback.memory.map, large.before.size());
    large.save(folder, "race");
    things.destroy(gpu.device);
    large.destroy();
    world.destroy();
    const int bad = gpu.finish() || wrong;
    if (!bad) std::puts("ray traced occlusion: ok");
    return bad;
}
