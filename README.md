# 3d_smoke

Bare WebGPU app. Each frame a compute shader writes a screen-space UV gradient to the canvas: red along x, green along y, blue at zero. Frame time is shown in the top left.

```sh
npm install
npm run dev
```

Requires a browser with WebGPU.
