const SHADOW_STEPS: i32 = 8;
const SHADOW_STEP: f32 = 1.0 / 16.0;
const SHADOW_SIGMA: f32 = 32.0;

@group(0) @binding(0) var density_in: texture_3d<f32>;
@group(0) @binding(1) var linear_sampler: sampler;
@group(0) @binding(2) var shadow_out: texture_storage_3d<rgba16float, write>;

// Half-resolution transmittance toward the key light. The raymarcher samples this
// once per step instead of marching SHADOW_STEPS itself.
@compute @workgroup_size(8, 8, 4)
fn shadow(@builtin(global_invocation_id) id: vec3<u32>) {
  let size = textureDimensions(shadow_out);
  if (any(id >= size)) {
    return;
  }

  let light_dir = normalize(vec3(0.5, 1.0, 0.3));
  var world = (vec3<f32>(id) + 0.5) / vec3<f32>(size) - vec3<f32>(0.5);
  var tau_light = 0.0;
  for (var step = 0; step < SHADOW_STEPS; step++) {
    world += light_dir * SHADOW_STEP;
    let uvw = world + vec3(0.5);
    if (any(uvw <= vec3(0.0)) || any(uvw >= vec3(1.0))) {
      break;
    }
    tau_light += textureSampleLevel(density_in, linear_sampler, uvw, 0.0).r * SHADOW_STEP;
  }
  textureStore(shadow_out, vec3<i32>(id), vec4(exp(-tau_light * SHADOW_SIGMA)));
}
