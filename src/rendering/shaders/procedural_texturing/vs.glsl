
uniform mat4 u_view_matrix;
uniform mat4 u_projection_matrix;
uniform float u_vertex_spacing; // typical distance between two neighbouring vertices of the mesh

layout(location = 0) in vec4 a_position;
layout(location = 1) in float a_scaling_field;
layout(location = 2) in vec3 a_rotation_field;
layout(location = 3) in vec3 a_edge_ref;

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
    if (u_pass == PASS_BACKGROUND)
    {
        // One triangle that covers the screen, on the far plane
        gl_Position = vec4(gl_VertexID == 1 ? 3.0 : -1.0, gl_VertexID == 2 ? 3.0 : -1.0, 1.0, 1.0);
        return;
    }

    int id_vertex = gl_VertexID;
    OceanUV vertex_uv = loadOceanVertexUV(id_vertex);
    vec3 N = normalize(vec3(
        texelFetch(u_vertices_normal, id_vertex * 3).x,
        texelFetch(u_vertices_normal, id_vertex * 3 + 1).x,
        texelFetch(u_vertices_normal, id_vertex * 3 + 2).x
    ));
    vec3 T = normalize(a_edge_ref - N * dot(a_edge_ref, N));
    vec3 B = normalize(cross(N, T));

    vec3 displaced_position = a_position.xyz;
    displaced_position += ocean(vertex_uv, T, B, N, u_vertex_spacing * u_scale_tex_coords, u_ocean_time, false).displacement;

    // Rest position: the fragment shader computes its barycentric coordinates in the rest triangle.
    frag_position = a_position.xyz;
    vec4 view_pos = u_view_matrix * vec4(displaced_position, 1.0);
    v_frag_position = view_pos.xyz;
    scaling_field = a_scaling_field;
    rotation_field = a_rotation_field;
    edge_ref = normalize(a_edge_ref).xyz;
    vertex_normal = N;
    debug_vs = (displaced_position - a_position.xyz) * 100;
    gl_Position = u_projection_matrix * view_pos;
}
