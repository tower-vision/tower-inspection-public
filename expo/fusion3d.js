/* Visor 3D mínimo en WebGL para la etapa 2D → 3D de "Ejecutar pipeline".

   Dibuja la nube densa (window.NUBE) y las fotos como planos con textura, cada una en la
   pose que calculó COLMAP. La cámara virtual es un modelo pinhole igual al de las fotos:
   rotación R (cámara ← torre), centro C, foco f y punto principal (px, py) en píxeles del
   lienzo. Así, parado en la pose de una foto, la nube cae exactamente sobre la foto. */
(function () {
  const PROJ = `
    uniform vec4 u_k;          // f, px, py, -
    uniform vec2 u_size;       // ancho y alto del lienzo (px)
    uniform mat4 u_view;
    vec4 project(vec3 X) {
      vec4 c = u_view * vec4(X, 1.0);
      float n = 0.02, f = 200.0;   // igual que NEAR y FAR
      return vec4((2.0 * u_k.x / u_size.x) * c.x + (2.0 * u_k.y / u_size.x - 1.0) * c.z,
                  -(2.0 * u_k.x / u_size.y) * c.y + (1.0 - 2.0 * u_k.z / u_size.y) * c.z,
                  (f + n) / (f - n) * c.z - 2.0 * f * n / (f - n), c.z);
    }`;
  const VS_POINTS = `
    attribute vec3 a_q; attribute vec3 a_rgb; attribute vec3 a_photo; attribute float a_layer;
    uniform vec3 u_min, u_span, u_vox; uniform float u_mix, u_scale;
    uniform vec3 u_fa, u_fb; uniform vec2 u_fr; uniform float u_maxpt, u_sat;
    uniform vec4 u_occ; uniform float u_margin;   // cono de la cámara al punto u_occ.xyz (en cámara), radio u_occ.w allí: se oculta lo que tapa                    // foco: segmento, radio y opacidad lejos de él
    varying vec3 v_c; varying float v_a;
    ${PROJ}
    void main() {
      vec3 X = u_min + a_q * u_span;
      vec3 ab = u_fb - u_fa;
      float h = clamp(dot(X - u_fa, ab) / max(dot(ab, ab), 1e-9), 0.0, 1.0);
      v_a = mix(1.0, u_fr.y, smoothstep(u_fr.x, 2.0 * u_fr.x, length(X - u_fa - h * ab)));
      gl_Position = project(X);
      float z = (u_view * vec4(X, 1.0)).z;
      if (u_occ.w > 0.0) {
        vec3 Xc = (u_view * vec4(X, 1.0)).xyz;
        float L = length(u_occ.xyz), tt = dot(Xc, u_occ.xyz / L);
        if (tt > 0.0 && tt < L - u_margin && length(Xc - tt * u_occ.xyz / L) < u_occ.w * tt / L) {
          gl_Position = vec4(2.0, 2.0, 2.0, 1.0); gl_PointSize = 0.0; v_a = 0.0; v_c = vec3(0.0); return;
        }
      }
      float vox = a_layer < 0.5 ? u_vox.x : (a_layer < 1.5 ? u_vox.y : u_vox.z);
      gl_PointSize = clamp(vox * u_k.x / max(z, 0.001) * u_scale, 1.0, u_maxpt);
      v_c = mix(a_photo, a_rgb, u_mix);
      float g = dot(v_c, vec3(0.299, 0.587, 0.114));
      v_c = clamp(mix(vec3(g), v_c, u_sat) * (1.0 + 0.25 * (u_sat - 1.0)) - 0.1 * (u_sat - 1.0), 0.0, 1.0);   // más saturado y con más contraste
    }`;
  const FS_POINTS = `
    precision mediump float;
    uniform vec4 u_rect; uniform float u_alpha, u_h;
    varying vec3 v_c; varying float v_a;
    void main() {
      vec2 p = vec2(gl_FragCoord.x, u_h - gl_FragCoord.y);
      if (p.x < u_rect.x || p.y < u_rect.y || p.x > u_rect.z || p.y > u_rect.w) discard;
      if (length(gl_PointCoord - 0.5) > 0.5) discard;              // discos, no cuadrados
      gl_FragColor = vec4(v_c, u_alpha * v_a);
    }`;
  const VS_QUAD = `
    attribute vec3 a_pos; attribute vec2 a_uv;
    varying vec2 v_uv;
    ${PROJ}
    void main() { gl_Position = project(a_pos); v_uv = a_uv; }`;
  const FS_QUAD = `
    precision mediump float;
    uniform sampler2D u_tex; uniform float u_alpha, u_edge;
    uniform vec4 u_uv;                                               // rectángulo de la foto dentro de su atlas
    varying vec2 v_uv;
    void main() {
      vec2 e = min(v_uv, 1.0 - v_uv);
      vec4 c = texture2D(u_tex, mix(u_uv.xy, u_uv.zw, v_uv));
      if (min(e.x, e.y * 1.333) < u_edge) c = vec4(1.0);           // borde blanco, como una copia
      gl_FragColor = vec4(c.rgb, u_alpha);
    }`;

  /* Líneas gruesas y puntos: ya vienen en coordenadas de pantalla (con su profundidad),
     así las fotos que están adelante los tapan. */
  const VS_LINE = `
    attribute vec3 a_p; attribute vec4 a_c; attribute vec3 a_uv;
    varying vec4 v_c; varying vec3 v_uv;
    void main() { gl_Position = vec4(a_p, 1.0); v_c = a_c; v_uv = a_uv; }`;
  const FS_LINE = `
    precision mediump float;
    varying vec4 v_c; varying vec3 v_uv;
    void main() {
      if (v_uv.z > 0.5) {                                          // punto: disco con borde oscuro
        float r = length(v_uv.xy);
        if (r > 1.0) discard;
        gl_FragColor = r > 0.68 ? vec4(0.1, 0.1, 0.1, v_c.a) : v_c;
      } else gl_FragColor = v_c;
    }`;
  const NEAR = 0.02, FAR = 200.0;

  function compile(gl, vs, fs) {
    const p = gl.createProgram();
    for (const [type, src] of [[gl.VERTEX_SHADER, vs], [gl.FRAGMENT_SHADER, fs]]) {
      const s = gl.createShader(type);
      gl.shaderSource(s, src);
      gl.compileShader(s);
      if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(s));
      gl.attachShader(p, s);
    }
    gl.linkProgram(p);
    if (!gl.getProgramParameter(p, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(p));
    const loc = {};
    const n = gl.getProgramParameter(p, gl.ACTIVE_UNIFORMS);
    for (let i = 0; i < n; i++) { const u = gl.getActiveUniform(p, i).name; loc[u] = gl.getUniformLocation(p, u); }
    const m = gl.getProgramParameter(p, gl.ACTIVE_ATTRIBUTES);
    for (let i = 0; i < m; i++) { const a = gl.getActiveAttrib(p, i).name; loc[a] = gl.getAttribLocation(p, a); }
    return { p, loc };
  }
  const b64 = (s) => Uint8Array.from(atob(s), (c) => c.charCodeAt(0));

  function photoPixels(img) {
    const canvas = document.createElement("canvas");
    canvas.width = img.naturalWidth;
    canvas.height = img.naturalHeight;
    const ctx = canvas.getContext("2d");
    ctx.drawImage(img, 0, 0);
    return ctx.getImageData(0, 0, canvas.width, canvas.height);
  }

  /* ---- rotaciones: matriz 3×3 (por filas) ↔ cuaternión, y slerp ---- */
  function toQuat(m) {
    const [a, b, c, d, e, f, g, h, i] = m, tr = a + e + i;
    let q;
    if (tr > 0) { const s = Math.sqrt(tr + 1) * 2; q = [(h - f) / s, (c - g) / s, (d - b) / s, s / 4]; }
    else if (a > e && a > i) { const s = Math.sqrt(1 + a - e - i) * 2; q = [s / 4, (b + d) / s, (c + g) / s, (h - f) / s]; }
    else if (e > i) { const s = Math.sqrt(1 + e - a - i) * 2; q = [(b + d) / s, s / 4, (f + h) / s, (c - g) / s]; }
    else { const s = Math.sqrt(1 + i - a - e) * 2; q = [(c + g) / s, (f + h) / s, s / 4, (d - b) / s]; }
    return q;
  }
  function fromQuat([x, y, z, w]) {
    return [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w),
      2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w),
      2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)];
  }
  function slerp(a, b, t) {
    let d = a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3];
    if (d < 0) { b = b.map((v) => -v); d = -d; }
    if (d > 0.9995) { const q = a.map((v, i) => v + t * (b[i] - v)); const n = Math.hypot(...q); return q.map((v) => v / n); }
    const th = Math.acos(d), s = Math.sin(th);
    return a.map((v, i) => (Math.sin((1 - t) * th) * v + Math.sin(t * th) * b[i]) / s);
  }
  /* Cámara que mira desde C hacia T, con z hacia arriba en el mundo. */
  function lookAt(C, T) {
    const z = norm(sub(T, C)), x = norm(cross(z, [0, 0, 1])), y = cross(z, x);
    return [...x, ...y, ...z];
  }
  const sub = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
  const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
  const norm = (a) => { const n = Math.hypot(...a) || 1; return a.map((v) => v / n); };

  class Fusion3D {
    constructor(canvas) {
      this.canvas = canvas;
      const gl = (this.gl = canvas.getContext("webgl", { alpha: true, antialias: true, premultipliedAlpha: false }));
      if (!gl) throw new Error("WebGL no disponible");
      this.pts = compile(gl, VS_POINTS, FS_POINTS);
      this.quad = compile(gl, VS_QUAD, FS_QUAD);
      this.line = compile(gl, VS_LINE, FS_LINE);
      this.lineBuf = gl.createBuffer();
      this.quads = [];
      this.resize();
    }

    resize() {
      const dpr = Math.min(2, Math.max(1, devicePixelRatio));
      this.canvas.width = Math.round(this.canvas.clientWidth * dpr);
      this.canvas.height = Math.round(this.canvas.clientHeight * dpr);
      this.dpr = dpr;
    }

    /* La nube: posiciones cuantizadas a 16 bits, colores y capa (tamaño de vóxel). */
    setCloud(N) {
      const gl = this.gl;
      this.cloud = N;
      // Decodificar los MB de base64 una sola vez: las próximas veces se reusa.
      N._dec ||= { q: new Uint16Array(b64(N.xyz).buffer), rgb: b64(N.rgb), layer: b64(N.capa) };
      const { q, rgb, layer } = N._dec;
      this.n = N.n;
      this.q = q; this.rgb = rgb;
      this.min = N.min; this.span = N.max.map((v, i) => (v - N.min[i]) / 65535);
      const buf = (data) => { const b = gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER, b); gl.bufferData(gl.ARRAY_BUFFER, data, gl.STATIC_DRAW); return b; };
      this.bq = buf(q); this.brgb = buf(rgb); this.blayer = buf(layer);
      this.photo = new Uint8Array(rgb);                  // colores tomados de la foto elegida
      this.bphoto = buf(this.photo);
    }

    /* Pinta cada punto con el color que tiene en la foto (solo los que esa cámara ve de frente). */
    paintFromPhoto(img, view) {
      const { width: W, height: H, data: pix } = photoPixels(img);
      const s = W / view.W, R = view.R, C = view.C, f = view.f * s, cx = view.cx * s, cy = view.cy * s;
      const GW = 200, GH = Math.round(200 * H / W), zbuf = new Float32Array(GW * GH).fill(Infinity);
      const n = this.n, q = this.q, mn = this.min, sp = this.span, uv = new Float32Array(n * 3);
      for (let i = 0; i < n; i++) {
        const X = mn[0] + q[3 * i] * sp[0] - C[0], Y = mn[1] + q[3 * i + 1] * sp[1] - C[1], Z = mn[2] + q[3 * i + 2] * sp[2] - C[2];
        const z = R[6] * X + R[7] * Y + R[8] * Z;
        uv[3 * i + 2] = -1;
        if (z <= 0.02) continue;
        const u = f * (R[0] * X + R[1] * Y + R[2] * Z) / z + cx, v = f * (R[3] * X + R[4] * Y + R[5] * Z) / z + cy;
        if (u < 0 || v < 0 || u >= W || v >= H) continue;
        uv[3 * i] = u; uv[3 * i + 1] = v; uv[3 * i + 2] = z;
        const k = ((v / H) * GH | 0) * GW + ((u / W) * GW | 0);
        if (z < zbuf[k]) zbuf[k] = z;
      }
      this.photo.set(this.rgb);
      for (let i = 0; i < n; i++) {
        const z = uv[3 * i + 2];
        if (z < 0) continue;
        const u = uv[3 * i], v = uv[3 * i + 1], k = ((v / H) * GH | 0) * GW + ((u / W) * GW | 0);
        if (z > zbuf[k] * 1.04 + 0.03) continue;           // tapado por algo más cerca: queda su color
        const o = ((v | 0) * W + (u | 0)) * 4;
        this.photo[3 * i] = pix[o]; this.photo[3 * i + 1] = pix[o + 1]; this.photo[3 * i + 2] = pix[o + 2];
      }
      const gl = this.gl;
      gl.bindBuffer(gl.ARRAY_BUFFER, this.bphoto);
      gl.bufferData(gl.ARRAY_BUFFER, this.photo, gl.STATIC_DRAW);
    }

    /* Un plano con la foto, a la distancia d de su cámara, que cubre todo su campo de vista. */
    addPhoto(src, view, d, uv = [0, 0, 1, 1]) {
      const gl = this.gl, R = view.R, C = view.C;
      const at = (u, v) => {
        const x = ((u - view.cx) / view.f) * d, y = ((v - view.cy) / view.f) * d;
        return [0, 1, 2].map((j) => C[j] + R[j] * x + R[3 + j] * y + R[6 + j] * d);
      };
      const buf = gl.createBuffer();
      const place = (dd) => {                                       // arma el plano a distancia dd
        d = dd;
        const corners = [at(0, 0), at(view.W, 0), at(view.W, view.H), at(0, view.H)];
        gl.bindBuffer(gl.ARRAY_BUFFER, buf);
        gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([
          ...corners[0], 0, 0, ...corners[1], 1, 0, ...corners[2], 1, 1,
          ...corners[0], 0, 0, ...corners[2], 1, 1, ...corners[3], 0, 1]), gl.DYNAMIC_DRAW);
        Object.assign(item, { corners, center: at(view.W / 2, view.H / 2), point: at(...view.px, d) });
      };
      const base = d;
      // Una textura por archivo: las fotos que vienen del mismo atlas la comparten.
      this.textures = this.textures || {};
      if (!this.textures[src]) {
        const tex = gl.createTexture();
        gl.bindTexture(gl.TEXTURE_2D, tex);
        gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, 1, 1, 0, gl.RGBA, gl.UNSIGNED_BYTE, new Uint8Array([240, 242, 241, 255]));
        for (const [k, v] of [[gl.TEXTURE_MIN_FILTER, gl.LINEAR], [gl.TEXTURE_MAG_FILTER, gl.LINEAR], [gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE], [gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE]])
          gl.texParameteri(gl.TEXTURE_2D, k, v);
        const loaded = new Promise((res) => {
          const img = new Image();
          img.onload = () => res(img);
          img.onerror = () => res(null);
          if (!src.endsWith(".js")) {
            img.src = src;
            return;
          }
          // Cada atlas entrega su JPEG en el propio script, sin compartir estado entre fotos.
          const atlas = document.createElement("script");
          atlas.src = src;
          atlas.onload = () => { img.src = atlas.image; atlas.remove(); };
          atlas.onerror = () => { atlas.remove(); res(null); };
          document.head.appendChild(atlas);
        }).then((img) => {
          if (!img || gl.isContextLost()) return null;
          // Pasar filas RGBA contiguas evita depender del formato interno del decodificador JPEG.
          const { width, height, data } = photoPixels(img);
          const pixels = new Uint8Array(data.buffer, data.byteOffset, data.byteLength);
          gl.bindTexture(gl.TEXTURE_2D, tex);
          gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, width, height, 0, gl.RGBA, gl.UNSIGNED_BYTE, pixels);
          return img;
        });
        this.textures[src] = { tex, loaded };
      }
      const { tex, loaded } = this.textures[src];
      const item = { buf, tex, uv, alpha: 0, ready: false, apex: C };
      place(base);
      item.scale = (m) => place(base * m);                          // de lejos, conos más grandes para que se vean
      item.loaded = loaded.then((img) => { item.ready = !!img; item.img = img; return img; });
      this.quads.push(item);
      return item;
    }

    /* Proyecta un punto 3D a píxeles del lienzo con la cámara actual (z ≤ 0: detrás). */
    project(cam, X) {
      const R = cam.R, d = sub(X, cam.C);
      const z = R[6] * d[0] + R[7] * d[1] + R[8] * d[2];
      return [cam.f * (R[0] * d[0] + R[1] * d[1] + R[2] * d[2]) / z + cam.px, cam.f * (R[3] * d[0] + R[4] * d[1] + R[5] * d[2]) / z + cam.py, z];
    }

    /* opts: cloud (opacidad de la nube), mix (0: colores de la foto, 1: los propios),
       rect (zona del lienzo donde se ve la nube), scale (tamaño de los puntos), edge,
       clip (recorta todo el cuadro —nube, fotos y líneas— a ese rectángulo). */
    render(cam, opts = {}) {
      const gl = this.gl, W = this.canvas.width, H = this.canvas.height;
      gl.viewport(0, 0, W, H);
      gl.clearColor(0, 0, 0, 0);
      gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
      if (opts.clip) {                                               // en GL la y crece hacia arriba
        const [x0, y0, x1, y1] = opts.clip.map(Math.round);
        gl.enable(gl.SCISSOR_TEST);
        gl.scissor(x0, H - y1, Math.max(0, x1 - x0), Math.max(0, y1 - y0));
      }
      gl.enable(gl.DEPTH_TEST);
      gl.depthFunc(gl.LEQUAL);
      gl.enable(gl.BLEND);
      gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
      const R = cam.R, C = cam.C;
      const t = [0, 1, 2].map((i) => -(R[3 * i] * C[0] + R[3 * i + 1] * C[1] + R[3 * i + 2] * C[2]));
      const view = new Float32Array([R[0], R[3], R[6], 0, R[1], R[4], R[7], 0, R[2], R[5], R[8], 0, t[0], t[1], t[2], 1]);
      const common = (pr) => {
        gl.useProgram(pr.p);
        gl.uniformMatrix4fv(pr.loc.u_view, false, view);
        gl.uniform4f(pr.loc.u_k, cam.f, cam.px, cam.py, 0);
        gl.uniform2f(pr.loc.u_size, W, H);
      };
      if (this.cloud && (opts.cloud ?? 0) > 0) {
        const pr = this.pts, L = pr.loc;
        common(pr);
        gl.uniform3fv(L.u_min, this.min); gl.uniform3fv(L.u_span, this.span.map((v) => v * 65535));   // a_q llega ya en 0–1
        gl.uniform3fv(L.u_vox, this.cloud.voxel);
        gl.uniform1f(L.u_mix, opts.mix ?? 1); gl.uniform1f(L.u_scale, (opts.scale ?? 2.1));
        gl.uniform1f(L.u_alpha, opts.cloud); gl.uniform1f(L.u_h, H);
        const r = opts.rect || [0, 0, W, H];
        gl.uniform4f(L.u_rect, r[0], r[1], r[2], r[3]);
        const fo = opts.focus;                                       // {a, b, r, dim}: resalta la nube cerca del segmento a–b
        gl.uniform3fv(L.u_fa, fo ? fo.a : [0, 0, 0]); gl.uniform3fv(L.u_fb, fo ? fo.b : [0, 0, 0]);
        gl.uniform2f(L.u_fr, fo ? fo.r : 1e9, fo ? fo.dim : 1);
        const oc = opts.occlude;                                     // {p, r, margin}: nada tapa el punto p desde esta cámara
        const pc = oc ? [0, 1, 2].map((i) => R[3 * i] * (oc.p[0] - C[0]) + R[3 * i + 1] * (oc.p[1] - C[1]) + R[3 * i + 2] * (oc.p[2] - C[2])) : [0, 0, 1];
        gl.uniform4f(L.u_occ, pc[0], pc[1], pc[2], oc ? oc.r : 0); gl.uniform1f(L.u_margin, oc ? oc.margin : 0);
        gl.uniform1f(L.u_sat, opts.saturation ?? 1);
        gl.uniform1f(L.u_maxpt, (opts.maxPoint ?? 20) * this.dpr);   // tope del tamaño de cada punto (px de CSS)
        const attr = (name, buf, size, type, normalized) => {
          gl.bindBuffer(gl.ARRAY_BUFFER, buf);
          gl.enableVertexAttribArray(L[name]);
          gl.vertexAttribPointer(L[name], size, type, normalized, 0, 0);
        };
        attr("a_q", this.bq, 3, gl.UNSIGNED_SHORT, true);
        attr("a_rgb", this.brgb, 3, gl.UNSIGNED_BYTE, true);
        attr("a_photo", this.bphoto, 3, gl.UNSIGNED_BYTE, true);
        attr("a_layer", this.blayer, 1, gl.UNSIGNED_BYTE, false);
        gl.drawArrays(gl.POINTS, 0, this.n);
        for (const a of ["a_q", "a_rgb", "a_photo", "a_layer"]) gl.disableVertexAttribArray(L[a]);
      }
      // Las fotos, de la más lejana a la más cercana (para que se mezclen bien al desvanecerse).
      const pr = this.quad, L = pr.loc;
      common(pr);
      const depth = (q) => this.project(cam, q.center)[2];
      const visible = this.quads.filter((q) => q.alpha > 0.002 && q.ready).sort((a, b) => depth(b) - depth(a));
      for (const q of visible) {
        gl.bindBuffer(gl.ARRAY_BUFFER, q.buf);
        gl.enableVertexAttribArray(L.a_pos); gl.vertexAttribPointer(L.a_pos, 3, gl.FLOAT, false, 20, 0);
        gl.enableVertexAttribArray(L.a_uv); gl.vertexAttribPointer(L.a_uv, 2, gl.FLOAT, false, 20, 12);
        gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, q.tex);
        gl.uniform1i(L.u_tex, 0); gl.uniform1f(L.u_alpha, q.alpha); gl.uniform1f(L.u_edge, q.edge ?? 0.012); gl.uniform4fv(L.u_uv, q.uv);
        gl.depthMask(q.alpha > 0.99);
        gl.drawArrays(gl.TRIANGLES, 0, 6);
      }
      gl.depthMask(true);
      if (opts.overlay) gl.disable(gl.DEPTH_TEST);                  // marcas siempre encima de la nube
      if (opts.lines?.length || opts.dots?.length) this.drawLines(cam, opts.lines || [], opts.dots || []);
      gl.disable(gl.SCISSOR_TEST);
    }

    /* lines: {a, b, color [r,g,b], alpha, width (px)}; dots: {p, color, alpha, size (px)}. */
    drawLines(cam, lines, dots) {
      const gl = this.gl, W = this.canvas.width, H = this.canvas.height, dpr = this.dpr, R = cam.R, out = [];
      const toCam = (X) => { const d = sub(X, cam.C); return [R[0] * d[0] + R[1] * d[1] + R[2] * d[2], R[3] * d[0] + R[4] * d[1] + R[5] * d[2], R[6] * d[0] + R[7] * d[1] + R[8] * d[2]]; };
      const depth = (z) => ((FAR + NEAR) / (FAR - NEAR) * z - 2 * FAR * NEAR / (FAR - NEAR)) / z;
      const scr = (c) => [cam.f * c[0] / c[2] + cam.px, cam.f * c[1] / c[2] + cam.py, depth(c[2])];
      const push = (x, y, z, col, a, u, v, round) => out.push(2 * x / W - 1, 1 - 2 * y / H, z, col[0], col[1], col[2], a, u, v, round);
      const near = 0.03;
      for (const s of lines) {
        if (!(s.alpha > 0.003)) continue;
        let a = toCam(s.a), b = toCam(s.b);
        if (a[2] < near && b[2] < near) continue;
        if (a[2] < near) { const k = (near - a[2]) / (b[2] - a[2]); a = a.map((v, i) => v + k * (b[i] - v)); }
        if (b[2] < near) { const k = (near - b[2]) / (a[2] - b[2]); b = b.map((v, i) => v + k * (a[i] - v)); }
        const A = scr(a), B = scr(b);
        let dx = B[0] - A[0], dy = B[1] - A[1];
        const len = Math.hypot(dx, dy);
        if (len < 0.01) continue;
        const w = (s.width || 1.5) * dpr / 2, nx = -dy / len * w, ny = dx / len * w;
        const c = s.color;
        push(A[0] + nx, A[1] + ny, A[2], c, s.alpha, 0, 1, 0); push(A[0] - nx, A[1] - ny, A[2], c, s.alpha, 0, -1, 0); push(B[0] + nx, B[1] + ny, B[2], c, s.alpha, 0, 1, 0);
        push(A[0] - nx, A[1] - ny, A[2], c, s.alpha, 0, -1, 0); push(B[0] - nx, B[1] - ny, B[2], c, s.alpha, 0, -1, 0); push(B[0] + nx, B[1] + ny, B[2], c, s.alpha, 0, 1, 0);
      }
      for (const d of dots) {
        if (!(d.alpha > 0.003)) continue;
        const c = toCam(d.p);
        if (c[2] < near) continue;
        const [x, y] = scr(c), z = depth(c[2] * 0.97), r = (d.size || 12) * dpr / 2, col = d.color;
        push(x - r, y - r, z, col, d.alpha, -1, -1, 1); push(x + r, y - r, z, col, d.alpha, 1, -1, 1); push(x + r, y + r, z, col, d.alpha, 1, 1, 1);
        push(x - r, y - r, z, col, d.alpha, -1, -1, 1); push(x + r, y + r, z, col, d.alpha, 1, 1, 1); push(x - r, y + r, z, col, d.alpha, -1, 1, 1);
      }
      if (!out.length) return;
      const pr = this.line, L = pr.loc;
      gl.useProgram(pr.p);
      gl.bindBuffer(gl.ARRAY_BUFFER, this.lineBuf);
      gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(out), gl.DYNAMIC_DRAW);
      gl.enableVertexAttribArray(L.a_p); gl.vertexAttribPointer(L.a_p, 3, gl.FLOAT, false, 40, 0);
      gl.enableVertexAttribArray(L.a_c); gl.vertexAttribPointer(L.a_c, 4, gl.FLOAT, false, 40, 12);
      gl.enableVertexAttribArray(L.a_uv); gl.vertexAttribPointer(L.a_uv, 3, gl.FLOAT, false, 40, 28);
      gl.depthMask(false);
      gl.drawArrays(gl.TRIANGLES, 0, out.length / 10);
      gl.depthMask(true);
      for (const a of ["a_p", "a_c", "a_uv"]) gl.disableVertexAttribArray(L[a]);
    }
  }

  Fusion3D.toQuat = toQuat;
  Fusion3D.fromQuat = fromQuat;
  Fusion3D.slerp = slerp;
  Fusion3D.lookAt = lookAt;
  window.Fusion3D = Fusion3D;
})();
