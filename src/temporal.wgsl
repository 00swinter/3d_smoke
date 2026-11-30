struct Camera {
  pos: vec3<f32>,
  right: vec3<f32>,
  up: vec3<f32>,
  forward: vec3<f32>,
  prev_pos: vec3<f32>,
  prev_right: vec3<f32>,
  prev_up: vec3<f32>,
  prev_forward: vec3<f32>,
}

struct FrameInfo {
  frame: f32,
  history_mix: f32,
  occ_dim: u32,
  pad: u32,
}

@group(0) @binding(0) var screen: texture_storage_2d<rgba8unorm, write>;
@group(0) @binding(1) var half_color: texture_2d<f32>;
@group(0) @binding(2) var history_in: texture_2d<f32>;
@group(0) @binding(3) var history_out: texture_storage_2d<rgba16float, write>;
@group(0) @binding(4) var linear_sampler: sampler;
@group(0) @binding(5) var<uniform> camera: Camera;
@group(0) @binding(6) var<uniform> frame: FrameInfo;

// Full-resolution upsample. History is reprojected with the previous camera and
// clamped to the current half-res neighborhood so the gradient-noise jitter settles
// without ghosting a camera move.
@compute @workgroup_size(8, 8)
fn temporal(@builtin(global_invocation_id) id: vec3<u32>) {
  let screen_size = textureDimensions(screen);
  if (id.x >= screen_size.x || id.y >= screen_size.y) {
    return;
  }

  let size = vec2<f32>(screen_size);
  var plane = (vec2<f32>(id.xy) + 0.5) / size * 2.0 - 1.0;
  plane.x *= size.x / size.y;
  plane.y = -plane.y;
  let ray_dir = normalize(camera.forward + camera.right * plane.x + camera.up * plane.y);

  let uv01 = (vec2<f32>(id.xy) + 0.5) / size;
  let current = textureSampleLevel(half_color, linear_sampler, uv01, 0.0);
  let half_size = vec2<i32>(textureDimensions(half_color));
  let nearest = clamp(vec2<i32>(uv01 * vec2<f32>(half_size)), vec2<i32>(0), half_size - 1);
  let depth = textureLoad(half_color, nearest, 0).a;

  var nmin = current.rgb;
  var nmax = current.rgb;
  for (var y = -1; y <= 1; y++) {
    for (var x = -1; x <= 1; x++) {
      let coord = clamp(nearest + vec2<i32>(x, y), vec2<i32>(0), half_size - 1);
      let sample = textureLoad(half_color, coord, 0).rgb;
      nmin = min(nmin, sample);
      nmax = max(nmax, sample);
    }
  }

  var color = current.rgb;
  if (frame.history_mix > 0.0 && depth >= 0.0) {
    let world = camera.pos + ray_dir * depth;
    let to_point = world - camera.prev_pos;
    let cz = dot(to_point, camera.prev_forward);
    if (cz > 0.01) {
      let aspect = size.x / size.y;
      let plane_x = dot(to_point, camera.prev_right) / cz;
      let plane_y = dot(to_point, camera.prev_up) / cz;
      let hist_uv = vec2(plane_x / aspect, -plane_y) * 0.5 + 0.5;
      if (all(hist_uv > vec2(0.0)) && all(hist_uv < vec2(1.0))) {
        let history = textureSampleLevel(history_in, linear_sampler, hist_uv, 0.0).rgb;
        let clamped = clamp(history, nmin, nmax);
        color = mix(current.rgb, clamped, frame.history_mix);
      }
    }
  }

  textureStore(screen, vec2<i32>(id.xy), vec4(color, 1.0));
  textureStore(history_out, vec2<i32>(id.xy), vec4(color, depth));
}
