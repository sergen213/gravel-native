// From pixels to UE's translated world, for passes that read its depth. The file before declares `origin` and `size`, the
// rendered part of UE's images, `depths`, and `now`, the first 59 rows of the View block. Half pixel p is full pixel 2 * p.
ivec2 halfSize() { return (size + 1) / 2; }
bool inside(ivec2 p) { return all(greaterThanEqual(p, ivec2(0))) && all(lessThan(p, halfSize())); }
uint indexOf(ivec2 p) {
    p = clamp(p, ivec2(0), halfSize() - 1);
    return uint(p.y * halfSize().x + p.x);
}
ivec2 full(ivec2 p) { return clamp(p, ivec2(0), size - 1); } // A full pixel of the rendered part.

// The translated world at a full pixel: place * distance, since the camera is its origin.
struct Lens { vec3 across, down, corner; };
Lens lensOf(vec3 right, vec3 up, vec3 ahead, vec2 zoom, vec2 jitter) {
    right /= zoom.x;
    up /= zoom.y;
    const vec2 pixel = vec2(2.0, -2.0) / vec2(size);
    Lens l;
    l.across = right * pixel.x;
    l.down = up * pixel.y;
    l.corner = ahead + right * (-1.0 - jitter.x) + up * (1.0 - jitter.y) + 0.5 * (l.across + l.down);
    return l;
}
Lens lensNow() { return lensOf(now[12].xyz, now[13].xyz, now[14].xyz, vec2(now[24].x, now[25].y), now[26].xy); }
vec3 placeAt(Lens l, vec2 fullPixel) { return l.corner + l.across * fullPixel.x + l.down * fullPixel.y; }

// The true side of the surface towards the camera, from the closer neighbour in each direction.
vec3 sideAt(Lens lens, ivec2 q, vec3 position, float z) {
    const float near = now[27].z;
    vec3 edges[2];
    [[unroll]] for (int axis = 0; axis < 2; ++axis) {
        const ivec2 step_ = axis == 0 ? ivec2(1, 0) : ivec2(0, 1);
        const ivec2 a = full(q - step_), b = full(q + step_);
        const float da = texelFetch(depths, origin + a, 0).x, db = texelFetch(depths, origin + b, 0).x;
        const float za = da > 0.0 ? near / da : 2.0 * z, zb = db > 0.0 ? near / db : 2.0 * z; // The sky is no surface.
        const bool first = a != q && (b == q || abs(za - z) < abs(zb - z));
        edges[axis] = first ? position - placeAt(lens, vec2(a)) * za : placeAt(lens, vec2(b)) * zb - position;
    }
    const vec3 across = cross(edges[0], edges[1]), toCamera = -normalize(position);
    const vec3 side = dot(across, across) > 0.0 && dot(across, across) < 1e30 ? normalize(across) : toCamera;
    return dot(side, toCamera) < 0.0 ? -side : side;
}
