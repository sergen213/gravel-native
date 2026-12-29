#include "check_world.hpp"

// The rays have to end where the picture of the small world is.
// With an argument, writes the comparison there as PPM. GRAVEL_RAYS_CAPTURE_ALL=1 also works here.
namespace {
struct Shares { double still, captured, skipped, sky, unseen, missed, taken; };
Shares shares() {
    const auto& n = gravel::rays::verdict().counts;
    double all = 0;
    for (uint32_t i = 0; i < 14; ++i) all += i < 9 || i > 11 ? double(n[i]) : 0;
    const double stills = double(n[0] + n[1] + n[2]), captured = double(n[3] + n[4] + n[5]);
    return {100 * double(n[0]) / stills, 100 * double(n[3]) / captured, 100 * double(n[6] + n[7] + n[8]) / all, 100 * double(n[12]) / all, 100 * double(n[13]) / all,
            100 * double(n[9]) / (stills + captured), 100 * double(n[10]) / double(n[6] + n[7] + n[8])};
}
} // namespace

int main(int count, char** arguments) {
    setenv("GRAVEL_RAYS", "check", 1);
    if (count > 1) setenv("GRAVEL_RAYS_PICTURES", arguments[1], 1);
    int wrong = 0;
    const auto expect = [&](bool good, const char* what) {
        if (!good) ++wrong, std::fprintf(stderr, "WRONG: %s\n", what);
    };
    check::Gpu gpu(true);
    require(gpu.abilities.rays, "ability");
    World world(gpu);
    const bool all = [] { const char* v = std::getenv("GRAVEL_RAYS_CAPTURE_ALL"); return v && *v == '1'; }();
    const auto judge = [&](const Things& things, uint32_t stills, uint32_t bodies) {
        const auto last = gravel::rays::verdict().number;
        for (int frame = 0; gravel::rays::verdict().number == last; ++frame) {
            require(frame < 1000, "a verdict within 1000 frames");
            world.begin();
            things.draw(world, stills, bodies);
        }
        return shares();
    };
    const auto good = [&](Shares s, const char* what) {
        expect((all || s.still > 99.5) && s.captured > 99.5, what);
        expect(s.skipped > 0.5 && s.sky > 1 && s.unseen < 0.2, "foliage, sky and nothing unknown");
        expect(s.missed < 0.2 && s.taken < 5, "the occlusion knows foliage from solid things");
    };
    const auto wait = [&] { require(gravel::waitIdle(gpu.device), "waitIdle"); };

    // Odd, and only a part of the images.
    world.resize({1300, 740}, {{13, 7}, {1281, 719}});
    world.begin();
    Things things(world, 40);
    things.draw(world, 60, 4);
    good(judge(things, 60, 4), "the scene is where the picture is");

    // UE fills the place of a mesh with another one.
    world.begin();
    auto changed = ball(24, 32, 0.4f);
    world.upload(things.vertices, Things::ballAt, changed.points.data(), changed.points.size() * 12);
    things.draw(world, 60, 4);
    good(judge(things, 60, 4), "a mesh that UE has overwritten");

    // Without a word about it the comparison has to notice.
    world.begin();
    changed = ball(24, 32, 0);
    for (auto& p : changed.points) p.z += 1;
    world.upload(things.vertices, Things::ballAt, changed.points.data(), changed.points.size() * 12, true);
    things.draw(world, 60, 4);
    if (!all) {
        judge(things, 60, 4); // The first verdict after a change still has frames of before.
        expect(judge(things, 60, 4).still < 90, "a wrong mesh is found");
    }

    // The buffers go and others come, probably at the same addresses.
    wait();
    things.destroy(gpu.device);
    world.begin();
    Things more(world, 200);
    more.draw(world, 60, 4);
    judge(more, 60, 4);
    good(judge(more, 60, 4), "new buffers");

    // As much as in a race: 0.65 million captured triangles and 400 static draws.
    world.resize({3840, 2160}, {{}, {3840, 2160}});
    judge(more, 240, 8);
    const auto large = judge(more, 240, 8);
    good(large, "the size of a race at 4K");
    std::fprintf(stderr, "4K, %u captured triangles, %u static draws: %.2f ms for the structures\n", gravel::rays::scene().tally.triangles,
                 gravel::rays::scene().tally.placed, milliseconds(gravel::rays::Stage::Meshes) + milliseconds(gravel::rays::Stage::Instances));

    wait();
    more.destroy(gpu.device);
    world.destroy();
    const int bad = gpu.finish() || wrong;
    if (!bad) std::puts("rays: ok");
    return bad;
}
