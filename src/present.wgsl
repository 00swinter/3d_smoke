struct View {
  slice: u32,
  mode: u32,
}

@group(0) @binding(0) var screen: texture_storage_2d<rgba8unorm, write>;
@group(0) @binding(1) var density_in: texture_3d<f32>;
@group(0) @binding(2) var velocity_in: texture_3d<f32>;
@group(0) @binding(3) var pressure_in: texture_3d<f32>;
@group(0) @binding(4) var<uniform> view: View;

fn heat(t: f32) -> vec3<f32> {
  let x = clamp(t, 0.0, 1.0);
  return clamp(vec3(x * 3.0, x * 3.0 - 1.0, x * 3.0 - 2.0), vec3(0.0), vec3(1.0));
}

@compute @workgroup_size(8, 8)
fn present(@builtin(global_invocation_id) id: vec3<u32>) {
  let screen_size = textureDimensions(screen);
  if (id.x >= screen_size.x || id.y >= screen_size.y) {
    return;
  }

  let grid_size = textureDimensions(density_in);
  let cell = min(
    vec2<i32>(vec2<f32>(id.xy) * vec2<f32>(grid_size.xy) / vec2<f32>(screen_size)),
    vec2<i32>(grid_size.xy) - 1,
  );
  // Grid +y is up; the screen's +y is down.
  let coord = vec3<i32>(cell.x, i32(grid_size.y) - 1 - cell.y, i32(min(view.slice, grid_size.z - 1)));

  var color: vec3<f32>;
  if (view.mode == 2u) {
    let v = textureLoad(velocity_in, coord, 0).xy;
    color = vec3(clamp(v * 0.5 + 0.5, vec2(0.0), vec2(1.0)), 0.0);
  } else if (view.mode == 3u) {
    let s = clamp(textureLoad(pressure_in, coord, 0).x, -1.0, 1.0);
    color = vec3(max(s, 0.0), 0.0, max(-s, 0.0));
  } else {
    color = heat(textureLoad(density_in, coord, 0).x);
  }

  textureStore(screen, vec2<i32>(id.xy), vec4(color, 1.0));
}
