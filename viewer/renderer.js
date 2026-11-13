/** Renderizado WebGL de puntos con buffers ordenados por distancia al centro. */
import { cameraCentroid, countInside } from './formats.js';

function shader(gl, type, source) {
  const result = gl.createShader(type);
  gl.shaderSource(result, source); gl.compileShader(result);
  if (!gl.getShaderParameter(result, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(result));
  return result;
}

const vertexShader = `
attribute vec3 a_position;
attribute vec3 a_color;
uniform mat3 u_rotation;
uniform vec2 u_pan;
uniform float u_distance;
uniform float u_aspect;
uniform float u_size;
varying vec3 v_color;
void main() {
  vec3 p = u_rotation * a_position;
  p.xy += u_pan;
  float depth = u_distance - p.z;
  // Perspectiva de 45 grados; distancias normalizadas alrededor del centro.
  float nearPlane = 0.001, farPlane = 10000.0;
  gl_Position = vec4(p.x * 2.41421356 / u_aspect, p.y * 2.41421356,
    ((farPlane + nearPlane) * depth - 2.0*farPlane*nearPlane) / (farPlane - nearPlane), depth);
  gl_PointSize = u_size;
  v_color = a_color;
}`;
const fragmentShader = `
precision mediump float;
varying vec3 v_color;
uniform bool u_round;
void main() {
  if (u_round && distance(gl_PointCoord, vec2(0.5)) > 0.5) discard;
  gl_FragColor = vec4(v_color, 1.0);
}`;

/** Mantiene buffers de GPU y navegación; solo dibuja cuando cambia la vista. */
export class PointViewer {
  constructor(canvas, onFrame) {
    this.canvas = canvas;
    this.gl = canvas.getContext('webgl', { antialias: false, alpha: true, powerPreference: 'high-performance' });
    if (!this.gl) throw new Error('Tu navegador no pudo iniciar WebGL. Probá habilitar la aceleración gráfica.');
    const gl = this.gl;
    this.program = gl.createProgram();
    const vs = shader(gl, gl.VERTEX_SHADER, vertexShader), fs = shader(gl, gl.FRAGMENT_SHADER, fragmentShader);
    gl.attachShader(this.program, vs); gl.attachShader(this.program, fs); gl.linkProgram(this.program);
    gl.deleteShader(vs); gl.deleteShader(fs);
    if (!gl.getProgramParameter(this.program, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(this.program));
    this.locations = {};
    for (const name of ['rotation', 'pan', 'distance', 'aspect', 'size', 'round']) this.locations[name] = gl.getUniformLocation(this.program, `u_${name}`);
    this.positionLocation = gl.getAttribLocation(this.program, 'a_position');
    this.colorLocation = gl.getAttribLocation(this.program, 'a_color');
    this.buffers = {};
    this.count = 0; this.visible = 0; this.cameraCount = 0;
    this.center = [0, 0, 0]; this.scale = 1;
    this.resetRotation(); this.distance = 3.4; this.pan = [0, 0];
    this.pointSize = 2; this.showCameras = true; this.showCenter = true; this.showSphere = true; this.clipping = false;
    this.navigationMode = 'rotate';
    this.onFrame = onFrame; this.queued = false;
    this.sphereRadius = null;
    gl.enable(gl.DEPTH_TEST);
    this.bindNavigation();
    new ResizeObserver(() => this.invalidate()).observe(canvas);
    canvas.addEventListener('webglcontextlost', event => {
      event.preventDefault(); this.contextLost = true;
      canvas.dispatchEvent(new CustomEvent('viewer-error', { detail: 'Se perdió el contexto gráfico. Recargá la página para volver a cargar la nube.' }));
    });
    canvas.addEventListener('webglcontextrestored', () => window.location.reload());
    this.invalidate();
  }

  /** Carga y ordena una vez; el radio modifica únicamente drawArrays.count. */
  setCloud(cloud, cameras, up = [0, 1, 0], manualCenter = null) {
    this.cancelNavigation?.();
    this.cloud = cloud; this.cameras = cameras;
    this.up = up; this.hasCenter = cameras.length > 0 || manualCenter !== null;
    this.selectingCenter = false;
    this.count = cloud.count; this.visible = cloud.count;
    let center;
    if (manualCenter) center = manualCenter;
    else if (cameras.length) center = cameraCentroid(cameras);
    else {
      // Pivote inicial para navegar hasta elegir un centro manual.
      const min = [Infinity, Infinity, Infinity], max = [-Infinity, -Infinity, -Infinity];
      for (let i = 0; i < cloud.positions.length; i++) { const j = i % 3; min[j] = Math.min(min[j], cloud.positions[i]); max[j] = Math.max(max[j], cloud.positions[i]); }
      center = min.map((value, j) => value / 2 + max[j] / 2);
    }
    this.center = center;
    const normalize = vector => { const norm = Math.hypot(...vector); return norm > 1e-8 ? vector.map(v => v / norm) : [0, 1, 0]; };
    const cross = (a, b) => [a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0]];
    const vertical = normalize(up);
    const right = normalize(cross(vertical, Math.abs(vertical[2]) > .95 ? [1, 0, 0] : [0, 0, 1]));
    const forward = cross(right, vertical);
    const basis = [right, vertical, forward];
    this.basis = basis;
    const oriented = (point, j) => basis[j].reduce((sum, value, axis) => sum + (point[axis] - center[axis]) * value, 0) / this.scale;
    const distances = new Float64Array(this.count);
    for (let i = 0; i < this.count; i++) {
      let squared = 0;
      for (let j = 0; j < 3; j++) squared += (cloud.positions[i * 3 + j] - center[j]) ** 2;
      distances[i] = squared;
    }
    const order = Uint32Array.from({ length: this.count }, (_, i) => i);
    order.sort((a, b) => distances[a] - distances[b]);
    this.pointOrder = order;
    this.distances = Float64Array.from(order, i => distances[i]);
    this.maxRadius = Math.sqrt(this.distances[this.count - 1]);
    this.scale = Math.sqrt(this.distances[Math.min(this.count - 1, Math.floor(this.count * .95))]) || 1;
    const positions = new Float32Array(this.count * 3), colors = new Uint8Array(this.count * 3);
    for (let i = 0; i < this.count; i++) {
      const point = cloud.positions.subarray(order[i] * 3, order[i] * 3 + 3);
      for (let j = 0; j < 3; j++) {
        positions[i * 3 + j] = oriented(point, j);
        colors[i * 3 + j] = cloud.colors[order[i] * 3 + j];
      }
    }
    this.upload('points', positions); this.upload('colors', colors);
    this.normalizedPositions = positions;
    const cameraPoints = new Float32Array(cameras.length * 3);
    cameras.forEach((point, i) => point.forEach((value, j) => { cameraPoints[i * 3 + j] = oriented(point, j); }));
    this.cameraCount = cameras.length; this.upload('cameras', cameraPoints);
    this.upload('center', new Float32Array([0, 0, 0]));
    this.sphereRadius = null; this.clipping = false; this.fit(true);
  }

  /** Cambia el pivote y reordena el recorte conservando la vista en pantalla. */
  setCenter(center) {
    const oldCenter = this.center, oldScale = this.scale;
    const { orientation, distance } = this, pan = [...this.pan];
    this.setCloud(this.cloud, this.cameras, this.up, center);
    const ratio = oldScale / this.scale;
    const delta = this.basis.map(axis => axis.reduce((sum, value, j) => sum + (oldCenter[j] - center[j]) * value, 0) / this.scale);
    this.orientation = orientation;
    const [x, y, z] = this.rotatePoint(delta);
    this.pan = [pan[0] * ratio - x, pan[1] * ratio - y];
    this.distance = distance * ratio + z;
    this.invalidate();
  }

  /** Proyecta los puntos visibles como el shader y devuelve el más cercano al clic. */
  pickPoint(clientX, clientY) {
    const rect = this.canvas.getBoundingClientRect();
    if (!rect.width || !rect.height) return null;
    const mouseX = clientX - rect.left, mouseY = clientY - rect.top;
    const r = this.rotationMatrix;
    const factor = rect.height * 2.41421356 / 2;
    let best = -1, bestDistance = Math.max(8, this.pointSize / 2) ** 2, bestDepth = Infinity;
    for (let i = 0; i < this.visible; i++) {
      const p = this.normalizedPositions, j = i * 3;
      const x = r[0] * p[j] + r[3] * p[j + 1] + r[6] * p[j + 2];
      const y = r[1] * p[j] + r[4] * p[j + 1] + r[7] * p[j + 2];
      const depth = this.distance - (r[2] * p[j] + r[5] * p[j + 1] + r[8] * p[j + 2]);
      if (depth < .001 || depth > 10000) continue;
      const screenX = rect.width / 2 + (x + this.pan[0]) * factor / depth;
      const screenY = rect.height / 2 - (y + this.pan[1]) * factor / depth;
      if (screenX < 0 || screenX > rect.width || screenY < 0 || screenY > rect.height) continue;
      const squared = (screenX - mouseX) ** 2 + (screenY - mouseY) ** 2;
      if (squared < bestDistance || (squared === bestDistance && depth < bestDepth)) {
        best = i; bestDistance = squared; bestDepth = depth;
      }
    }
    return best < 0 ? null : Array.from(this.cloud.positions.subarray(this.pointOrder[best] * 3, this.pointOrder[best] * 3 + 3));
  }

  upload(name, data) {
    const gl = this.gl;
    if (!this.buffers[name]) this.buffers[name] = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, this.buffers[name]); gl.bufferData(gl.ARRAY_BUFFER, data, gl.STATIC_DRAW);
  }

  /** Incluye los puntos en la frontera; nunca recalcula el centro al recortar. */
  crop(enabled, radius) {
    this.clipping = enabled && this.hasCenter;
    this.radius = radius;
    this.visible = this.clipping && radius < this.maxRadius
      ? countInside(this.distances, radius) : this.count;
    if (this.clipping && this.sphereRadius !== radius) {
      const vertices = [], r = radius / this.scale;
      for (let axis = 0; axis < 3; axis++) for (let i = 0; i < 128; i++) {
        for (const angle of [i / 128 * Math.PI * 2, (i + 1) / 128 * Math.PI * 2]) {
          const p = [0, 0, 0]; p[axis] = Math.cos(angle) * r; p[(axis + 1) % 3] = Math.sin(angle) * r; vertices.push(...p);
        }
      }
      this.upload('sphere', new Float32Array(vertices)); this.sphereRadius = radius;
    }
    this.invalidate(); return this.visible;
  }

  /** Encuadra los puntos visibles alrededor del centro de recorte. */
  fit(reset = false) {
    if (reset) this.resetRotation();
    this.pan = [0, 0];
    const typicalIndex = Math.max(0, Math.min(this.visible - 1, Math.floor(this.visible * .98)));
    const extent = this.visible ? Math.sqrt(this.distances[typicalIndex]) / this.scale : .1;
    const aspect = this.canvas.clientWidth / Math.max(1, this.canvas.clientHeight);
    this.distance = Math.max(.01, extent * 2.9 / Math.min(1, aspect));
    this.invalidate();
  }

  resetRotation() {
    this.orientation = [0, 0, 0, 1];
    this.rotate(.35, 0); this.rotate(0, .18);
  }

  /** Acumula el giro sobre los ejes de pantalla, sin topes ni polos. */
  rotate(horizontal, vertical) {
    const angle = Math.hypot(horizontal, vertical);
    if (!angle) return;
    const factor = Math.sin(angle / 2) / angle;
    const ax = vertical * factor, ay = horizontal * factor, aw = Math.cos(angle / 2);
    const [x, y, z, w] = this.orientation;
    // Premultiplicar mantiene los ejes del gesto independientes de la orientación.
    const next = [aw*x + ax*w + ay*z, aw*y + ay*w - ax*z,
      aw*z + ax*y - ay*x, aw*w - ax*x - ay*y];
    const norm = Math.hypot(...next);
    this.orientation = next.map(value => value / norm);
  }

  /** Matriz en orden de columnas, compartida por WebGL y la selección de puntos. */
  get rotationMatrix() {
    const [x, y, z, w] = this.orientation;
    return [1 - 2*(y*y + z*z), 2*(x*y + z*w), 2*(x*z - y*w),
      2*(x*y - z*w), 1 - 2*(x*x + z*z), 2*(y*z + x*w),
      2*(x*z + y*w), 2*(y*z - x*w), 1 - 2*(x*x + y*y)];
  }

  rotatePoint(point) {
    const r = this.rotationMatrix;
    return [0, 1, 2].map(i => r[i]*point[0] + r[i + 3]*point[1] + r[i + 6]*point[2]);
  }

  bindNavigation() {
    let drag = null;
    const canvas = this.canvas;
    const notify = (active, event) => canvas.dispatchEvent(new CustomEvent('viewer-navigation', {
      detail: { active, mode: active ? (drag.pan || event.shiftKey ? 'pan' : 'rotate') : this.navigationMode,
        startX: drag?.startX, startY: drag?.startY, x: event?.clientX, y: event?.clientY },
    }));
    const finish = () => {
      if (!drag) return;
      const pointerId = drag.pointerId;
      drag = null;
      notify(false);
      if (canvas.hasPointerCapture?.(pointerId)) canvas.releasePointerCapture(pointerId);
    };
    this.cancelNavigation = finish;
    canvas.addEventListener('contextmenu', event => event.preventDefault());
    canvas.addEventListener('pointerdown', event => {
      if (!this.count || drag || ![0, 1, 2].includes(event.button)) return;
      event.preventDefault();
      canvas.focus(); canvas.setPointerCapture(event.pointerId);
      drag = { x: event.clientX, y: event.clientY, startX: event.clientX, startY: event.clientY,
        pointerId: event.pointerId,
        moved: false, pick: this.selectingCenter && event.button === 0 && !event.shiftKey,
        pan: this.navigationMode === 'pan' || event.shiftKey || event.button !== 0 };
    });
    canvas.addEventListener('pointermove', event => {
      if (!drag || event.pointerId !== drag.pointerId) return;
      if (Math.hypot(event.clientX - drag.startX, event.clientY - drag.startY) > 4) drag.moved = true;
      // Un clic para elegir el centro no debe mover la nube por el temblor de la mano.
      if (!drag.moved) return;
      const dx = event.clientX - drag.x, dy = event.clientY - drag.y;
      if (drag.pan || event.shiftKey) {
        const factor = this.distance * 2 / (Math.max(1, canvas.clientHeight) * 2.41421356);
        this.pan[0] += dx * factor; this.pan[1] -= dy * factor;
      } else {
        const sensitivity = Math.PI / Math.max(1, Math.min(canvas.clientWidth, canvas.clientHeight));
        this.rotate(dx * sensitivity, dy * sensitivity);
      }
      notify(true, event);
      drag.x = event.clientX; drag.y = event.clientY; this.invalidate();
    });
    canvas.addEventListener('pointerup', event => {
      if (!drag || event.pointerId !== drag.pointerId) return;
      const pick = drag.pick && !drag.moved && this.selectingCenter
        && Math.hypot(event.clientX - drag.startX, event.clientY - drag.startY) <= 4;
      finish();
      if (pick) canvas.dispatchEvent(new CustomEvent('viewer-center-picked', { detail: this.pickPoint(event.clientX, event.clientY) }));
    });
    for (const type of ['pointercancel', 'lostpointercapture']) canvas.addEventListener(type, event => {
      if (event.pointerId === drag?.pointerId) finish();
    });
    globalThis.addEventListener?.('blur', finish);
    canvas.addEventListener('wheel', event => {
      event.preventDefault();
      const delta = event.deltaY * (event.deltaMode === 1 ? 16 : event.deltaMode === 2 ? canvas.clientHeight : 1);
      this.distance = Math.max(.002, Math.min(5000, this.distance * Math.exp(Math.max(-1, Math.min(1, delta * .001)))));
      this.invalidate();
    }, { passive: false });
    canvas.addEventListener('dblclick', () => { if (this.count && !this.selectingCenter) this.fit(true); });
    canvas.addEventListener('keydown', event => {
      if (!this.count) return;
      if (event.key === 'Escape') finish();
      if (['ArrowLeft', 'ArrowRight', 'ArrowUp', 'ArrowDown', '+', '-', 'f', 'r'].includes(event.key)) event.preventDefault();
      if (event.key === 'ArrowLeft') this.rotate(-.1, 0);
      if (event.key === 'ArrowRight') this.rotate(.1, 0);
      if (event.key === 'ArrowUp') this.rotate(0, -.1);
      if (event.key === 'ArrowDown') this.rotate(0, .1);
      if (event.key === '+') this.distance *= .9;
      if (event.key === '-') this.distance *= 1.1;
      if (event.key === 'f') this.fit();
      if (event.key === 'r') this.fit(true);
      this.invalidate();
    });
  }

  invalidate() {
    if (this.queued || this.contextLost) return;
    this.queued = true;
    requestAnimationFrame(time => { this.queued = false; this.draw(); this.onFrame(time); });
  }

  draw() {
    const gl = this.gl, canvas = this.canvas;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const width = Math.round(canvas.clientWidth * dpr), height = Math.round(canvas.clientHeight * dpr);
    if (canvas.width !== width || canvas.height !== height) { canvas.width = width; canvas.height = height; }
    gl.viewport(0, 0, width, height); gl.clearColor(0, 0, 0, 0); gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
    if (!this.count) return;
    gl.useProgram(this.program);
    const u = this.locations;
    gl.uniformMatrix3fv(u.rotation, false, this.rotationMatrix); gl.uniform2f(u.pan, ...this.pan);
    gl.uniform1f(u.distance, this.distance); gl.uniform1f(u.aspect, width / Math.max(1, height));
    gl.uniform1f(u.size, this.pointSize * dpr); gl.uniform1i(u.round, true);
    this.bindPosition('points');
    gl.enableVertexAttribArray(this.colorLocation); gl.bindBuffer(gl.ARRAY_BUFFER, this.buffers.colors);
    gl.vertexAttribPointer(this.colorLocation, 3, gl.UNSIGNED_BYTE, true, 0, 0);
    gl.drawArrays(gl.POINTS, 0, this.visible);
    gl.disableVertexAttribArray(this.colorLocation);
    if (this.clipping && this.showSphere) {
      gl.vertexAttrib3f(this.colorLocation, .44, .58, .39); gl.uniform1i(u.round, false);
      this.bindPosition('sphere'); gl.drawArrays(gl.LINES, 0, 128 * 2 * 3);
    }
    // Marcadores en primer plano para ubicar el centro y las tomas con facilidad.
    gl.disable(gl.DEPTH_TEST); gl.uniform1i(u.round, true);
    if (this.showCameras && this.cameraCount) {
      this.bindPosition('cameras'); gl.vertexAttrib3f(this.colorLocation, .39, .81, .88);
      gl.uniform1f(u.size, 4 * dpr); gl.drawArrays(gl.POINTS, 0, this.cameraCount);
    }
    if (this.showCenter && this.hasCenter) {
      this.bindPosition('center'); gl.vertexAttrib3f(this.colorLocation, .73, .93, .58);
      gl.uniform1f(u.size, 9 * dpr); gl.drawArrays(gl.POINTS, 0, 1);
    }
    gl.enable(gl.DEPTH_TEST);
  }

  bindPosition(name) {
    const gl = this.gl;
    gl.bindBuffer(gl.ARRAY_BUFFER, this.buffers[name]);
    gl.enableVertexAttribArray(this.positionLocation); gl.vertexAttribPointer(this.positionLocation, 3, gl.FLOAT, false, 0, 0);
  }
}
