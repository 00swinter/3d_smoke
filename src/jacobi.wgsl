// Appended to sparse.wgsl. Indirect Poisson Jacobi solver over active 8³ bricks with synchronized 10³ aprons.
// Floor external apron holds Neumann center pressure; 5 open external faces and EMPTY_BRICK hold Dirichlet p = 0.

@group(0) @binding(0) var<storage, read> active_bricks: ActiveBricks;
@group(0) @binding(1) var pressure_in: texture_3d<f32>;
@group(0) @binding(2) var divergence_in: texture_3d<f32>;
@group(0) @binding(3) var pressure_out: texture_storage_3d<rgba16float, write>;

@compute @workgroup_size(8, 8, 8)
fn jacobi(
  @builtin(workgroup_id) workgroup_id: vec3<u32>,
  @builtin(local_invocation_id) local_pos: vec3<u32>,
) {
  let brick_id = active_bricks.ids[workgroup_id.x];
  let texel = vec3<i32>(interior_texel(brick_id, local_pos));

  let sum = textureLoad(pressure_in, texel - vec3<i32>(1, 0, 0), 0).x
    + textureLoad(pressure_in, texel + vec3<i32>(1, 0, 0), 0).x
    + textureLoad(pressure_in, texel - vec3<i32>(0, 1, 0), 0).x
    + textureLoad(pressure_in, texel + vec3<i32>(0, 1, 0), 0).x
    + textureLoad(pressure_in, texel - vec3<i32>(0, 0, 1), 0).x
    + textureLoad(pressure_in, texel + vec3<i32>(0, 0, 1), 0).x;

  let div = textureLoad(divergence_in, texel, 0).x;
  let p_next = (sum - div) / 6.0;
  textureStore(pressure_out, texel, vec4<f32>(p_next, 0.0, 0.0, 0.0));
}
