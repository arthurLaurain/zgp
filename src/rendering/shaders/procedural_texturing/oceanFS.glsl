const int WAVE_TRAINS_COUNT = 5;
const float OCEAN_PI = 3.14159265358979323846;
const float OCEAN_GRAVITY = 9.81;
const float EXEMPLAR_FREQUENCY = 10.0;

uniform sampler2D u_exemplar_texture;
uniform float u_wave_wavelengths[WAVE_TRAINS_COUNT];
uniform float u_wave_orientations[WAVE_TRAINS_COUNT];
uniform float u_wave_profiles[WAVE_TRAINS_COUNT];
uniform samplerBuffer u_rotation_tile;
uniform samplerBuffer u_dir_ref_tile;
uniform samplerBuffer u_normal_samples;
uniform sampler2D profile_map;

struct FragmentUV {
    uint samples[3];
    vec2 uvs[3];
    float distance_to_boundary[3];
};

struct FP
{
    vec2 uv;
    vec2 dx;
    vec2 dy;
};

struct FragmentFP
{
    uint samples[3];
    FP fp[3];
    float distance_to_boundary[3];
};

struct control_fields {
    float speed;
    float orientation;
    float frequency;
    float profile;
};

struct wave_train_query {
    float wavelength;
    float orientation;
    float profile;
};

struct TB_transform_data {
    float intensity;
    mat3 transform;
};

FP make_fp(vec2 uv, vec2 dx, vec2 dy)
{
    FP fp;
    fp.uv = uv;
    fp.dx = dx;
    fp.dy = dy;
    return fp;
}

mat3 translate(vec2 offset) {
    return mat3(
        1.0, 0.0, 0.0,
        0.0, 1.0, 0.0,
        offset.x, offset.y, 1.0
    );
}

mat2 rotate2D(float theta)
{
  return mat2(cos(theta), sin(theta), -sin(theta), cos(theta));
}

mat3 rotate3D(float angle) {
    float c = cos(angle);
    float s = sin(angle);
    return mat3(
        c, s, 0.0,
        -s, c, 0.0,
        0.0, 0.0, 1.0
    );
}

mat3 scale(vec2 amount) {
    return mat3(
        amount.x, 0.0, 0.0,
        0.0, amount.y, 0.0,
        0.0, 0.0, 1.0
    );
}

vec2 transform_point(vec2 A, mat3 T) {
    return (T * vec3(A, 1)).xy;
}

vec2 transform_direction(vec2 A, mat3 T) {
    return (T * vec3(A, 0)).xy;
}

FP footprint_transform_fp(FP P, mat3 T) {
    FP ans;

    ans.uv = transform_point(P.uv, T);
    ans.dx = transform_direction(P.dx, T);
    ans.dy = transform_direction(P.dy, T);

    return ans;
}

vec2 hash(uint seed) {
    float id = float(seed);
    return fract(sin(vec2(id * 12.9898, id * 78.233)) * 43758.5453);
}

float get_sigma(FP P, float frequency, float profile) {
    const float var0 = 0.0;
    const float var1 = 0.0;
    const float var2 = 0.0;
    const float var3 = 0.2;

    float max_p = max(length(P.dx), length(P.dy));
    float x = clamp(max_p * frequency, 0.0, 1.0);
    float y = clamp(profile, 0.0, 1.0);
    float a = (var1 - var0) * x + var0;
    float b = (var3 - var2) * x + var2;
    return (b - a) * y + a;
}

control_fields sample_control_fields(wave_train_query query) {
    control_fields fields;
    fields.speed = sqrt((query.wavelength * OCEAN_GRAVITY) / (2.0 * OCEAN_PI));
    fields.orientation = query.orientation;
    fields.frequency = 1.0 / max(query.wavelength, 0.0001);
    fields.profile = query.profile;
    return fields;
}

mat3 waveTransform(control_fields fields, float time) {
    return translate(vec2(
        fields.frequency * -fields.speed * time / EXEMPLAR_FREQUENCY,
        0.0
    ))
        * rotate3D(fields.orientation)
        * scale(vec2(fields.frequency))
        * scale(vec2(1.0 / EXEMPLAR_FREQUENCY));
}

vec2 TB_tiling_and_blending(
    FragmentFP fragmentFP,
    TB_transform_data transform_data
) {
    vec2 displacement = vec2(0.0);
    float weight_sum = 0.0;

    for (int tile = 0; tile < 3; ++tile) {
        uint sample_id = fragmentFP.samples[tile];
        if (sample_id == 0xffffffffu) continue;

        float weight = max(fragmentFP.distance_to_boundary[tile], 0.0);
        FP fp = footprint_transform_fp(fragmentFP.fp[tile], transform_data.transform);

        fp.uv = fp.uv + hash(sample_id);
        vec2 sample_value = textureGrad(u_exemplar_texture, fp.uv, fp.dx, fp.dy).rg;
        displacement += weight * sample_value;
        weight_sum += weight;
    }

    if (weight_sum > 0.000001) {
        displacement /= weight_sum;
    }
    return displacement * transform_data.intensity;
}

float H(vec2 G) {
	return texture(profile_map, (G * 0.5 + 0.5)).r;
}

vec3 oceanSlopeSigma(
    FragmentUV fragment_uv,
    float footprint_scale,
    float time
) {
    FragmentFP fragmentFP;

    fragmentFP.samples = fragment_uv.samples;
    fragmentFP.distance_to_boundary = fragment_uv.distance_to_boundary;
    fragmentFP.fp[0] = make_fp(fragment_uv.uvs[0],dFdx(footprint_scale * fragment_uv.uvs[0]), dFdy(footprint_scale * fragment_uv.uvs[0]));
    fragmentFP.fp[1] = make_fp(fragment_uv.uvs[1],dFdx(footprint_scale * fragment_uv.uvs[1]), dFdy(footprint_scale * fragment_uv.uvs[1]));
    fragmentFP.fp[2] = make_fp(fragment_uv.uvs[2],dFdx(footprint_scale * fragment_uv.uvs[2]), dFdy(footprint_scale * fragment_uv.uvs[2]));

    vec3 edge_ref_tile[3];
    edge_ref_tile[0] = texelFetch(u_dir_ref_tile, int(fragmentFP.samples[0])).rgb;
    edge_ref_tile[1] = texelFetch(u_dir_ref_tile, int(fragmentFP.samples[1])).rgb;
    edge_ref_tile[2] = texelFetch(u_dir_ref_tile, int(fragmentFP.samples[2])).rgb;

    float w[3];
    float sum_distance = fragmentFP.distance_to_boundary[0] + fragmentFP.distance_to_boundary[1] + fragmentFP.distance_to_boundary[2];
    w[0] = fragmentFP.distance_to_boundary[0] / sum_distance;
    w[1] = fragmentFP.distance_to_boundary[1] / sum_distance;
    w[2] = fragmentFP.distance_to_boundary[2] / sum_distance;

    vec3 rotation_per_sample[3];
    rotation_per_sample[0] = texelFetch(u_rotation_tile, int(fragmentFP.samples[0])).rgb;
    rotation_per_sample[1] = texelFetch(u_rotation_tile, int(fragmentFP.samples[1])).rgb;
    rotation_per_sample[2] = texelFetch(u_rotation_tile, int(fragmentFP.samples[2])).rgb;
    vec3 interpolated_rotation = w[0] * rotation_per_sample[0] + w[1] * rotation_per_sample[1] + w[2] * rotation_per_sample[2];
    
    float angle_per_sample[3];
    angle_per_sample[0] = 0;
    angle_per_sample[1] = 0;
    angle_per_sample[2] = 0;

    vec3 normal_per_sample[3];
    normal_per_sample[0] = texelFetch(u_normal_samples, int(fragmentFP.samples[0])).rgb;
    normal_per_sample[1] = texelFetch(u_normal_samples, int(fragmentFP.samples[1])).rgb;
    normal_per_sample[2] = texelFetch(u_normal_samples, int(fragmentFP.samples[2])).rgb;

    for (int i = 0; i < 3; i++)
    {
        if (length(interpolated_rotation) > 0.)
        {
            vec3 normal_sample = normalize(normal_per_sample[i]);
            angle_per_sample[i] = atan(dot(normal_sample, cross(edge_ref_tile[i], interpolated_rotation)), dot(edge_ref_tile[i], interpolated_rotation));
        }
        mat2 rotation_transform = inverse(rotate2D(angle_per_sample[i]));
        fragmentFP.fp[i].uv = rotation_transform * fragmentFP.fp[i].uv;
        fragmentFP.fp[i].dx = rotation_transform * fragmentFP.fp[i].dx;
        fragmentFP.fp[i].dy = rotation_transform * fragmentFP.fp[i].dy;
    }

    float O = 0;
    float sigma = 0;
    for (int i = 0; i < WAVE_TRAINS_COUNT; ++i) {
        wave_train_query query = wave_train_query(
            u_wave_wavelengths[i],
            u_wave_orientations[i],
            u_wave_profiles[i]
        );
        if (query.profile <= 0.0) continue;

        control_fields fields = sample_control_fields(query);
        TB_transform_data transform_data = TB_transform_data(
            fields.profile,
            waveTransform(fields, time)
        );
        vec2 G = TB_tiling_and_blending(fragmentFP, transform_data);
        float magnitude = length(G);
        if (magnitude > 0.000001) {
            G = normalize(G) * tanh(magnitude);
        }
        O += H(G) / (fields.frequency * 2.0 * OCEAN_PI);
        sigma += get_sigma(fragmentFP.fp[0], fields.frequency, fields.profile);

        
    }
    FP P = fragmentFP.fp[0];
    mat2 dUV = mat2(P.dx, P.dy);
    dUV = inverse(transpose(dUV));
    vec2 dO = vec2(dFdx(O), dFdy(O));
    vec2 slope = dUV * dO;
    return vec3(slope, sigma);
}
