// Is the surface that UE's picture shows here in the ray scene? Foliage, everything with holes and whatever found no room
// are not. UE's material says nothing about that: palm trunks and spectators have the id of solid ground. So this asks the
// scene itself, with a ray that only covers the depth of the pixel. `along`: from the camera, one unit of distance long.
// The file before declares `scene`. The ray needs no bound but its own: it stays within `slack` of the surface.
bool hasSurface(vec3 along, float z) {
    if (!(z < 1e7 && dot(along, along) < 1e6)) return false; // Written so that numbers that are not finite send no ray.
    const float slack = 1.0 + 0.002 * z;
    rayQueryEXT ray;
    rayQueryInitializeEXT(ray, scene, gl_RayFlagsOpaqueEXT | gl_RayFlagsTerminateOnFirstHitEXT, 0xffu, along * (z - slack), 0.0,
                          along, 2.0 * slack);
    while (rayQueryProceedEXT(ray)) {}
    return rayQueryGetIntersectionTypeEXT(ray, true) != gl_RayQueryCommittedIntersectionNoneEXT;
}
