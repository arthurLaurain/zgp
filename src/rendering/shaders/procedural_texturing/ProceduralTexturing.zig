const ProceduralTexturing = @This();

const zstbi = @import("zstbi");
const std = @import("std");
const gl = @import("gl");
const Shader = @import("../../Shader.zig");
const VAO = @import("../../VAO.zig");
const VBO = @import("../../VBO.zig");
const IBO = @import("../../IBO.zig");
const TEXTURE2D = @import("../../Texture2D.zig");
const c = @import("c");
const BlendingMode = @import("../../../modules/SurfaceMeshProceduralTexturing.zig").BlendingMode;
const vec = @import("../../../geometry/vec.zig");
const TextureBuffer = @import("../../../rendering/TextureBuffer.zig");
const Vec2f = vec.Vec2f;
const Vec3f = vec.Vec3f;
const Vec4f = vec.Vec4f;
const SurfaceMesh = @import("../../../models/surface/SurfaceMesh.zig");

const mat = @import("../../../geometry/mat.zig");

var global_instance: ?ProceduralTexturing = null;

fn init_global() void {
    if (global_instance) |_| return;

    global_instance = init() catch unreachable;
    Shader.register(&global_instance.?.program);
}
pub fn instance() *ProceduralTexturing {
    init_global();
    return &global_instance.?;
}

pub const TextureData = struct {
    exemplar_texture: TEXTURE2D,
    exemplar_texture_priority: ?TEXTURE2D,
    exemplar_texture_normal: ?TEXTURE2D,
    exemplar_texture_roughness: ?TEXTURE2D,
    profile_map: TEXTURE2D,
};

program: Shader,

view_matrix_uniform: c_int = undefined,
projection_matrix_uniform: c_int = undefined,
ambiant_color_uniform: c_int = undefined,
light_position_uniform: c_int = undefined,
id_exemplar_texture: c_int = undefined,
exemplar_texture_uniform: c_int = undefined,
exemplar_texture_priority_uniform: c_int = undefined,
exemplar_texture_normal_uniform: c_int = undefined,
exemplar_texture_roughness_uniform: c_int = undefined,
profile_map_uniform: c_int = undefined,
scale_tex_coords_uniform: c_int = undefined,
compensate_distorsions_uniform: c_int = undefined,
micro_priority_uniform: c_int = undefined,
blending_mode_uniform: c_int = undefined,
tbo_info_triangles_uniform: c_int = undefined,
tbo_info_vertices_uniform: c_int = undefined,
tbo_vertices_normal_uniform: c_int = undefined,
tbo_uvs_triangles_uniform: c_int = undefined,
tbo_corrected_uvs_uniform: c_int = undefined,
tbo_scaling_uniform: c_int = undefined,
tbo_rotation_uniform: c_int = undefined,
tbo_dir_ref_tile_uniform: c_int = undefined,
tbo_normal_samples_uniform: c_int = undefined,
tbo_samples_texture_position_uniform: c_int = undefined,
tbo_vertex_uvs_uniform: c_int = undefined,
visu_option_uniform: c_int = undefined,
visu_sample_uniform: c_int = undefined,
draw_albedo_focused_patch_uniform: c_int = undefined,
normal_interpolated_uniform: c_int = undefined,
footprint_scale_uniform: c_int = undefined,
ocean_time_uniform: c_int = undefined,
wave_wavelengths_uniform: c_int = undefined,
wave_orientations_uniform: c_int = undefined,
wave_profiles_uniform: c_int = undefined,

position_attrib: VAO.VertexAttribInfo = undefined,
edge_ref_attrib: VAO.VertexAttribInfo = undefined,

const VertexAttrib = enum { position, edge_ref };

fn init() !ProceduralTexturing {
    var pt: ProceduralTexturing = .{
        .program = Shader.init(),
    };

    const vertex_shader_source = try std.mem.concat(std.heap.page_allocator, u8, &.{
        @embedFile("oceanVS.glsl"),
        "\n",
        @embedFile("vs.glsl"),
    });
    defer std.heap.page_allocator.free(vertex_shader_source);
    const fragment_shader_source = try std.mem.concat(std.heap.page_allocator, u8, &.{
        @embedFile("oceanFS.glsl"),
        "\n",
        @embedFile("fs.glsl"),
    });
    defer std.heap.page_allocator.free(fragment_shader_source);

    try pt.program.setShader(.vertex, vertex_shader_source);
    try pt.program.setShader(.fragment, fragment_shader_source);
    try pt.program.linkProgram();
    try pt.linkAttributes();

    return pt;
}

pub fn reload(pt: *ProceduralTexturing, vertex_shader_source: []const u8, fragment_shader_source: []const u8) !void {
    var new_program = Shader.init();
    errdefer new_program.deinit();
    try new_program.setShader(.vertex, vertex_shader_source);
    try new_program.setShader(.fragment, fragment_shader_source);
    try new_program.linkProgram();

    pt.program.deinit();
    pt.program = new_program;
    try pt.linkAttributes();
}

pub fn linkAttributes(pt: *ProceduralTexturing) !void {
    pt.view_matrix_uniform = gl.GetUniformLocation(pt.program.index, "u_view_matrix");
    pt.projection_matrix_uniform = gl.GetUniformLocation(pt.program.index, "u_projection_matrix");
    pt.ambiant_color_uniform = gl.GetUniformLocation(pt.program.index, "u_ambiant_color");
    pt.light_position_uniform = gl.GetUniformLocation(pt.program.index, "u_light_position");
    pt.exemplar_texture_uniform = gl.GetUniformLocation(pt.program.index, "u_exemplar_texture");
    pt.exemplar_texture_priority_uniform = gl.GetUniformLocation(pt.program.index, "u_exemplar_texture_priority");
    pt.exemplar_texture_normal_uniform = gl.GetUniformLocation(pt.program.index, "u_exemplar_texture_normal");
    pt.exemplar_texture_roughness_uniform = gl.GetUniformLocation(pt.program.index, "u_exemplar_texture_roughness");
    pt.profile_map_uniform = gl.GetUniformLocation(pt.program.index, "profile_map");
    pt.scale_tex_coords_uniform = gl.GetUniformLocation(pt.program.index, "u_scale_tex_coords");
    pt.compensate_distorsions_uniform = gl.GetUniformLocation(pt.program.index, "u_compensate_distorsions");
    pt.micro_priority_uniform = gl.GetUniformLocation(pt.program.index, "u_micro_priority");
    pt.blending_mode_uniform = gl.GetUniformLocation(pt.program.index, "u_blending_mode");
    pt.tbo_info_triangles_uniform = gl.GetUniformLocation(pt.program.index, "u_info_triangles");
    pt.tbo_info_vertices_uniform = gl.GetUniformLocation(pt.program.index, "u_info_vertices");
    pt.tbo_vertices_normal_uniform = gl.GetUniformLocation(pt.program.index, "u_vertices_normal");
    pt.tbo_uvs_triangles_uniform = gl.GetUniformLocation(pt.program.index, "u_triangle_uvs");
    pt.tbo_corrected_uvs_uniform = gl.GetUniformLocation(pt.program.index, "u_corrected_uvs");
    pt.tbo_scaling_uniform = gl.GetUniformLocation(pt.program.index, "u_scaling_tile");
    pt.tbo_rotation_uniform = gl.GetUniformLocation(pt.program.index, "u_rotation_tile");
    pt.tbo_dir_ref_tile_uniform = gl.GetUniformLocation(pt.program.index, "u_dir_ref_tile");
    pt.visu_option_uniform = gl.GetUniformLocation(pt.program.index, "u_visu_option");
    pt.visu_sample_uniform = gl.GetUniformLocation(pt.program.index, "u_visu_sample");
    pt.draw_albedo_focused_patch_uniform = gl.GetUniformLocation(pt.program.index, "u_visu_albedo_one_patch");
    pt.tbo_normal_samples_uniform = gl.GetUniformLocation(pt.program.index, "u_normal_samples");
    pt.tbo_samples_texture_position_uniform = gl.GetUniformLocation(pt.program.index, "u_samples_texture_position");
    pt.tbo_vertex_uvs_uniform = gl.GetUniformLocation(pt.program.index, "u_vertex_uvs");
    pt.normal_interpolated_uniform = gl.GetUniformLocation(pt.program.index, "u_normal_interpolated");
    pt.footprint_scale_uniform = gl.GetUniformLocation(pt.program.index, "u_footprint_scale");
    pt.ocean_time_uniform = gl.GetUniformLocation(pt.program.index, "u_ocean_time");
    pt.wave_wavelengths_uniform = gl.GetUniformLocation(pt.program.index, "u_wave_wavelengths[0]");
    pt.wave_orientations_uniform = gl.GetUniformLocation(pt.program.index, "u_wave_orientations[0]");
    pt.wave_profiles_uniform = gl.GetUniformLocation(pt.program.index, "u_wave_profiles[0]");
    pt.position_attrib = .{
        .index = @intCast(gl.GetAttribLocation(pt.program.index, "a_position")),
        .size = 3,
        .type = gl.FLOAT,
        .normalized = false,
    };

    pt.edge_ref_attrib = .{
        .index = @intCast(gl.GetAttribLocation(pt.program.index, "a_edge_ref")),
        .size = 3,
        .type = gl.FLOAT,
        .normalized = false,
    };
}

pub fn deinit(tf: *ProceduralTexturing) void {
    tf.program.deinit();
}

pub const Parameters = struct {
    shader: *ProceduralTexturing,
    vao: VAO,
    textureData: TextureData = undefined,
    view_matrix: [16]f32 = undefined,
    projection_matrix: [16]f32 = undefined,
    ambiant_color: [4]f32 = .{ 0.1, 0.1, 0.1, 1 },
    light_position: [3]f32 = .{ 10, 0, 100 },
    tbo_info_triangles: TextureBuffer,
    tbo_info_vertices: TextureBuffer,
    tbo_normal_vertices: TextureBuffer,
    tbo_neigh_selected_vertices: TextureBuffer,
    tbo_triangle_uvs: TextureBuffer,
    tbo_corrected_uvs: TextureBuffer,
    tbo_scaling_tile: TextureBuffer,
    tbo_rotation_tile: TextureBuffer,
    tbo_dir_ref_tile: TextureBuffer,
    tbo_normal_samples: TextureBuffer,
    tbo_samples_texture_position: TextureBuffer,
    tbo_vertex_uvs: TextureBuffer,
    vertices_normal_vbo: ?VBO = undefined,
    vertices_position_vbo: ?VBO = undefined,
    face_triangle_uvs: ?VBO = undefined,
    vertex_uvs_vbo: ?VBO = null,
    corrected_uvs_vbo: ?VBO = undefined,
    edge_ref_vbo: VBO = undefined,
    dir_ref_tile_vbo: VBO = undefined,
    normal_samples_vbo: VBO = undefined,
    samples_texture_position_vbo: ?VBO = null,
    scale_tex_coords: f32 = 1,
    compensate_distorsions: bool = false,
    mixmax_micro_priority: f32 = 0.001,
    blending_mode: BlendingMode = BlendingMode.LINEAR,
    visu_option: u32 = 0,
    visu_sample: u32 = 0,
    draw_albedo_for_focused_patch: bool = false,
    normal_interpolated: bool = true,
    footprint_scale: f32 = 1.0,
    wave_wavelengths: [5]f32 = .{ 15.0, 8.0, 3.0, 0.7, 0.2 },
    wave_orientations: [5]f32 = .{ 1.5, 1.5, 1.5, 1.5, 1.5 },
    wave_profiles: [5]f32 = .{ 0.2, 0.0, 0.0, 0.0, 0.0 },
    ocean_time: f32 = 0.0,

    pub fn init() Parameters {
        return .{
            .shader = instance(),
            .vao = VAO.init(),
            .tbo_info_triangles = .init(),
            .tbo_info_vertices = .init(),
            .tbo_normal_vertices = .init(),
            .tbo_neigh_selected_vertices = .init(),
            .tbo_triangle_uvs = .init(),
            .tbo_corrected_uvs = .init(),
            .tbo_scaling_tile = .init(),
            .tbo_rotation_tile = .init(),
            .tbo_dir_ref_tile = .init(),
            .tbo_normal_samples = .init(),
            .tbo_samples_texture_position = .init(),
            .tbo_vertex_uvs = .init(),
        };
    }

    pub fn deinit(p: *Parameters) void {
        p.vao.deinit();
        p.tbo_info_triangles.deinit();
        p.tbo_info_vertices.deinit();
        p.tbo_normal_vertices.deinit();
        p.tbo_neigh_selected_vertices.deinit();
        p.tbo_scaling_tile.deinit();
        p.tbo_rotation_tile.deinit();
        p.tbo_triangle_uvs.deinit();
        p.tbo_dir_ref_tile.deinit();
        p.tbo_samples_texture_position.deinit();
        p.tbo_vertex_uvs.deinit();
        p.textureData.exemplar_texture.deinit();
        p.tbo_corrected_uvs.deinit();
        if (p.textureData.exemplar_texture_normal) |*t| {
            t.deinit();
        }
        if (p.textureData.exemplar_texture_priority) |*t| {
            t.deinit();
        }
        if (p.textureData.exemplar_texture_roughness) |*t| {
            t.deinit();
        }
        p.textureData.profile_map.deinit();
        p.shader.deinit();
        p.edge_ref_vbo.deinit();
        p.tbo_normal_samples.deinit();
    }

    pub fn setVertexAttribArray(p: *Parameters, attrib: VertexAttrib, vbo: VBO, stride: isize, pointer: usize) void {
        const attrib_info = switch (attrib) {
            .position => p.shader.position_attrib,
            .edge_ref => p.shader.edge_ref_attrib,
        };
        p.vao.enableVertexAttribArray(attrib_info, vbo, stride, pointer);
    }
    pub fn unsetVertexAttribArray(p: *Parameters, attrib: VertexAttrib) void {
        const attrib_info = switch (attrib) {
            .position => p.shader.position_attrib,
            .edge_ref => p.shader.edge_ref_attrib,
        };
        p.vao.disableVertexAttribArray(attrib_info);
    }

    pub fn initFieldTBOBuffer(p: *Parameters, size: usize) void {
        p.tbo_scaling_tile.bufferMemoryAllocation(size * @sizeOf(f32), gl.R32F);
        p.tbo_rotation_tile.bufferMemoryAllocation(size * @sizeOf(Vec3f), gl.RGB32F);
    }

    pub fn updateFieldTBO(tbo: TextureBuffer, cells: std.ArrayList(SurfaceMesh.Cell), samplesID_per_vertex: SurfaceMesh.CellData(.vertex, i32), field_datatype: type, field: SurfaceMesh.CellData(.vertex, field_datatype)) void {
        for (cells.items) |cell| {

            // we only care about cells which have a sample snapped to
            const value_sample_snapped_to_cell = samplesID_per_vertex.value(cell);
            if (value_sample_snapped_to_cell == -1) continue;
            tbo.updateTextureBufferObject(@intCast(value_sample_snapped_to_cell), field_datatype, field.value(cell));
        }
    }

    pub fn draw(p: *Parameters, ibo: IBO) void {
        gl.UseProgram(p.shader.program.index);
        defer gl.UseProgram(0);

        gl.ActiveTexture(gl.TEXTURE0);
        gl.BindTexture(gl.TEXTURE_2D, p.textureData.exemplar_texture.index);
        gl.Uniform1i(p.shader.exemplar_texture_uniform, 0);
        defer gl.BindTexture(gl.TEXTURE_BUFFER, 0);

        if (p.textureData.exemplar_texture_normal) |t| {
            gl.ActiveTexture(gl.TEXTURE1);
            gl.BindTexture(gl.TEXTURE_2D, t.index);
            gl.Uniform1i(p.shader.exemplar_texture_normal_uniform, 1);
        }

        if (p.textureData.exemplar_texture_priority) |t| {
            gl.ActiveTexture(gl.TEXTURE2);
            gl.BindTexture(gl.TEXTURE_2D, t.index);
            gl.Uniform1i(p.shader.exemplar_texture_priority_uniform, 2);
        }

        if (p.textureData.exemplar_texture_roughness) |t| {
            gl.ActiveTexture(gl.TEXTURE3);
            gl.BindTexture(gl.TEXTURE_2D, t.index);
            gl.Uniform1i(p.shader.exemplar_texture_roughness_uniform, 3);
        }

        p.tbo_info_vertices.bindBufferToShader(4, ibo.index, gl.R32UI);
        gl.Uniform1i(p.shader.tbo_info_triangles_uniform, 4);

        p.tbo_info_triangles.bindBufferToShader(5, p.vertices_position_vbo.?.index, gl.R32F);
        gl.Uniform1i(p.shader.tbo_info_vertices_uniform, 5);

        p.tbo_normal_vertices.bindBufferToShader(6, p.vertices_normal_vbo.?.index, gl.R32F);
        gl.Uniform1i(p.shader.tbo_vertices_normal_uniform, 6);

        p.tbo_triangle_uvs.bindBufferToShader(7, p.face_triangle_uvs.?.index, gl.R32UI);
        gl.Uniform1i(p.shader.tbo_uvs_triangles_uniform, 7);

        if (p.corrected_uvs_vbo) |corrected_uvs_vbo| {
            // The VBO stores one RG texel per corrected UV corner.
            p.tbo_corrected_uvs.bindBufferToShader(8, corrected_uvs_vbo.index, gl.RG32F);
            gl.Uniform1i(p.shader.tbo_corrected_uvs_uniform, 8);
        }

        gl.ActiveTexture(gl.TEXTURE0 + 9);
        gl.BindTexture(gl.TEXTURE_BUFFER, p.tbo_scaling_tile.texture_index);
        gl.Uniform1i(p.shader.tbo_scaling_uniform, 9);

        gl.ActiveTexture(gl.TEXTURE0 + 10);
        gl.BindTexture(gl.TEXTURE_BUFFER, p.tbo_rotation_tile.texture_index);
        gl.Uniform1i(p.shader.tbo_rotation_uniform, 10);

        p.tbo_dir_ref_tile.bindBufferToShader(11, p.dir_ref_tile_vbo.index, gl.RGB32F);
        gl.Uniform1i(p.shader.tbo_dir_ref_tile_uniform, 11);

        p.tbo_normal_samples.bindBufferToShader(12, p.normal_samples_vbo.index, gl.RGB32F);
        gl.Uniform1i(p.shader.tbo_normal_samples_uniform, 12);

        p.tbo_samples_texture_position.bindBufferToShader(13, p.samples_texture_position_vbo.?.index, gl.RG32F);
        gl.Uniform1i(p.shader.tbo_samples_texture_position_uniform, 13);

        p.tbo_vertex_uvs.bindBufferToShader(14, p.vertex_uvs_vbo.?.index, gl.R32UI);
        gl.Uniform1i(p.shader.tbo_vertex_uvs_uniform, 14);

        gl.ActiveTexture(gl.TEXTURE0 + 15);
        gl.BindTexture(gl.TEXTURE_2D, p.textureData.profile_map.index);
        gl.Uniform1i(p.shader.profile_map_uniform, 15);

        gl.Uniform4fv(p.shader.ambiant_color_uniform, 1, @ptrCast(&p.ambiant_color));
        gl.Uniform3fv(p.shader.light_position_uniform, 1, @ptrCast(&p.light_position));
        gl.UniformMatrix4fv(p.shader.view_matrix_uniform, 1, gl.FALSE, @ptrCast(&p.view_matrix));
        gl.UniformMatrix4fv(p.shader.projection_matrix_uniform, 1, gl.FALSE, @ptrCast(&p.projection_matrix));
        gl.Uniform1f(p.shader.scale_tex_coords_uniform, p.scale_tex_coords);
        gl.Uniform1i(p.shader.compensate_distorsions_uniform, @intFromBool(p.compensate_distorsions));
        gl.Uniform1f(p.shader.micro_priority_uniform, p.mixmax_micro_priority);
        gl.Uniform1i(p.shader.blending_mode_uniform, @backingInt(p.blending_mode));
        gl.Uniform1ui(p.shader.visu_option_uniform, p.visu_option);
        gl.Uniform1ui(p.shader.visu_sample_uniform, p.visu_sample);
        gl.Uniform1i(p.shader.draw_albedo_focused_patch_uniform, @intFromBool(p.draw_albedo_for_focused_patch));
        gl.Uniform1i(p.shader.normal_interpolated_uniform, @intFromBool(p.normal_interpolated));
        gl.Uniform1f(p.shader.footprint_scale_uniform, p.footprint_scale);
        const ocean_time = if (p.ocean_time == 0.0)
            @as(f32, @floatFromInt(c.SDL_GetTicks())) * 0.001
        else
            p.ocean_time;
        gl.Uniform1f(p.shader.ocean_time_uniform, ocean_time);
        gl.Uniform1fv(p.shader.wave_wavelengths_uniform, 5, @ptrCast(&p.wave_wavelengths));
        gl.Uniform1fv(p.shader.wave_orientations_uniform, 5, @ptrCast(&p.wave_orientations));
        gl.Uniform1fv(p.shader.wave_profiles_uniform, 5, @ptrCast(&p.wave_profiles));
        gl.BindVertexArray(p.vao.index);
        defer gl.BindVertexArray(0);
        gl.BindBuffer(gl.ELEMENT_ARRAY_BUFFER, ibo.index);
        defer gl.BindBuffer(gl.ELEMENT_ARRAY_BUFFER, 0);
        gl.DrawElements(gl.TRIANGLES, @intCast(ibo.nb_indices), gl.UNSIGNED_INT, 0);
    }
};
