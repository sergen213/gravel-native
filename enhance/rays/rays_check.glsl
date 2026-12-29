// UE's inputs of set 0, as its vertex shaders for the base pass declare them.
#extension GL_GOOGLE_include_directive : require
vec4 project(vec3 world, vec4 rows[59]) { // Translated world to clip, row vectors.
    return world.x * rows[0] + world.y * rows[1] + world.z * rows[2] + rows[3];
}
