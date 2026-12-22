
uniform mat4 u_view_matrix;
uniform mat4 u_projection_matrix;

layout(location = 0) in vec4 a_position;
layout(location = 1) in float a_scaling_field;
layout(location = 2) in vec3 a_rotation_field;
layout(location = 3) in vec3 a_edge_ref;

uniform samplerBuffer u_vertices_normal;
uniform usamplerBuffer u_vertex_uvs;
uniform float u_scale_tex_coords;
uniform float u_ocean_time;

VertexUV loadVertexUV(int vertex_id) {
    int base = vertex_id * 12;
    VertexUV vertex_uv;
    for (int tile = 0; tile < 3; ++tile) {
        vertex_uv.samples[tile] = texelFetch(u_vertex_uvs, base + tile).r;
        vertex_uv.uvs[tile] = vec2(
            uintBitsToFloat(texelFetch(u_vertex_uvs, base + 3 + tile * 2).r),
            uintBitsToFloat(texelFetch(u_vertex_uvs, base + 4 + tile * 2).r)
        ) * u_scale_tex_coords;
        vertex_uv.distance_to_boundary[tile] =
            uintBitsToFloat(texelFetch(u_vertex_uvs, base + 9 + tile).r);
    }
    return vertex_uv;
}

mat3 compute_TBN(vec3 N, vec3 v)
{
  vec3 T = normalize(cross(N, v));
  vec3 B = cross(N, T);
  return mat3(T, B, N);
}

out vec3 frag_position;
out vec3 v_frag_position;
out float scaling_field;
out vec3 rotation_field;
out vec3 edge_ref;
smooth out vec3 vertex_normal;
out vec3 debug_vs;
void main()
{
    int id_vertex = gl_VertexID;
    VertexUV vertex_uv = loadVertexUV(id_vertex);
    vec3 N = normalize(vec3(
        texelFetch(u_vertices_normal, id_vertex * 3).x,
        texelFetch(u_vertices_normal, id_vertex * 3 + 1).x,
        texelFetch(u_vertices_normal, id_vertex * 3 + 2).x
    ));
    vec3 T = a_edge_ref - N * dot(a_edge_ref, N);
    if (dot(T, T) > 0.000001) {
        T = normalize(T);
    } else {
        T = cross(N, vec3(0.0, 0.0, 1.0));
        if (dot(T, T) <= 0.000001) {
            T = cross(N, vec3(0.0, 1.0, 0.0));
        }
        T = normalize(T);
    }
    vec3 B = normalize(cross(N, T));

    vec3 displaced_position = a_position.xyz;
    displaced_position += oceanPatchDisplacement(vertex_uv, T, B, N, u_ocean_time);

    frag_position = displaced_position;
    vec4 view_pos = u_view_matrix * vec4(displaced_position, 1.0);
    v_frag_position = view_pos.xyz;
    scaling_field = a_scaling_field;
    rotation_field = a_rotation_field;
    edge_ref = normalize(a_edge_ref).xyz;
    vertex_normal = N;
    debug_vs = vec3(vertex_uv.samples[0], vertex_uv.samples[1], vertex_uv.samples[2]);
    gl_Position = u_projection_matrix * view_pos;
}
