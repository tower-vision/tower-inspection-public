/** Interfaz de selección de archivos, navegación y recorte esférico. */
import { parsePLY, parseCameras, validateCameras } from './formats.js';
import { PointViewer } from './renderer.js';

const $ = id => document.getElementById(id);
const number = value => new Intl.NumberFormat('es-AR', { maximumFractionDigits: 0 }).format(value);
const decimal = value => new Intl.NumberFormat('es-AR', { maximumFractionDigits: 3 }).format(value);
let viewer, cloud = null, positions = [], currentName = '', currentSubtitle = '', radius = 0, loadSequence = 0;
let frameTimes = [], lastFrame = 0, idleTimer;

function frame(time) {
  if (lastFrame && time - lastFrame < 250) frameTimes.push(time - lastFrame);
  else frameTimes = [];
  if (frameTimes.length > 25) frameTimes.shift();
  lastFrame = time;
  if (frameTimes.length >= 3) $('fps').textContent = `${Math.round(1000 / (frameTimes.reduce((a, b) => a + b, 0) / frameTimes.length))} FPS`;
  clearTimeout(idleTimer);
  idleTimer = setTimeout(() => { $('fps').textContent = 'En reposo'; frameTimes = []; }, 700);
}

function message(text = '') { $('message').textContent = text; $('message').hidden = !text; }
function busy(value, text = 'Cargando reconstrucción…') {
  $('loading').hidden = !value; $('loading-label').textContent = text;
  $('open-cameras').disabled = value;
  $('viewport').setAttribute('aria-busy', String(value));
}
async function requestJSON(url) {
  const response = await fetch(url);
  const data = await response.json();
  if (!response.ok) throw new Error(data.error || 'No se pudo leer la reconstrucción.');
  return data;
}

/** Reinicia el recorte al cambiar de nube o de sistema de cámaras. */
function displayCloud(cameras, up) {
  viewer.setCloud(cloud, cameras, up); positions = cameras;
  radius = viewer.maxRadius;
  $('file-title').textContent = currentName;
  $('file-subtitle').textContent = `${number(cloud.count)} puntos · ${currentSubtitle}`;
  $('empty').hidden = true;
  $('clip').checked = false;
  for (const id of ['clip', 'sphere', 'restore']) $(id).disabled = !cameras.length;
  $('radius').disabled = true; $('radius-value').disabled = true;
  $('radius').value = 1000;
  $('radius-value').value = Number(radius.toPrecision(7));
  $('radius-value').max = radius;
  $('sphere').checked = viewer.showSphere;
  $('fit').disabled = false;
  $('centroid').textContent = cameras.length ? viewer.center.map(value => decimal(value)).join('  /  ') : 'Sin poses cargadas';
  $('camera-count').textContent = cameras.length ? `Promedio de ${number(cameras.length)} posiciones registradas` : 'Cargá las poses para habilitar el recorte.';
  updateCrop();
}

function updateCrop() {
  if (!cloud) return;
  const enabled = $('clip').checked && positions.length > 0;
  $('radius').disabled = !enabled; $('radius-value').disabled = !enabled;
  const visible = viewer.crop(enabled, radius);
  $('visible-count').textContent = number(visible);
  const percent = visible / cloud.count * 100;
  $('retained-percent').textContent = `${decimal(percent)} %`;
  $('retained-fill').style.width = `${percent}%`;
}

/** Abre un PLY del repositorio y recupera sus poses del mismo submodelo. */
async function loadReconstruction(id) {
  if (!id) return;
  const sequence = ++loadSequence;
  busy(true); message();
  try {
    const query = `?file=${encodeURIComponent(id)}`;
    const cameraRequest = requestJSON(`/api/cameras${query}`).then(data => ({ data }), error => ({ error }));
    const response = await fetch(`/api/ply${query}`);
    if (!response.ok) throw new Error((await response.json()).error);
    const buffer = await response.arrayBuffer();
    busy(true, 'Preparando puntos y cámaras…');
    await new Promise(resolve => requestAnimationFrame(resolve));
    const parsed = parsePLY(buffer);
    const cameraResult = await cameraRequest;
    if (sequence !== loadSequence) return;
    let cameras = [];
    if (cameraResult.data) cameras = validateCameras(cameraResult.data.positions);
    cloud = parsed; currentName = id.split('/').slice(0, -1).join(' / ') || id;
    currentSubtitle = id.split('/').at(-1);
    displayCloud(cameras, cameraResult.data?.up);
    if (cameraResult.error) message(cameraResult.error.message);
    else if (parsed.skipped) message(`Se omitieron ${number(parsed.skipped)} puntos con coordenadas inválidas.`);
  } catch (error) { if (sequence === loadSequence) message(error.message); }
  finally { if (sequence === loadSequence) busy(false); }
}

/** Abre archivos externos localmente; no asocia poses de otra reconstrucción. */
async function loadLocalPLY(file) {
  if (!file) return;
  const sequence = ++loadSequence;
  busy(true); message();
  try {
    const buffer = await file.arrayBuffer();
    if (sequence !== loadSequence) return;
    const parsed = parsePLY(buffer);
    cloud = parsed; currentName = file.name; currentSubtitle = 'Archivo local';
    $('reconstruction').value = '';
    displayCloud([]);
    message('PLY abierto. Para recortar desde el centro de las cámaras, cargá sus poses con «Cámaras…» (images.bin, images.txt o JSON).');
  } catch (error) { if (sequence === loadSequence) message(error.message); }
  finally { if (sequence === loadSequence) busy(false); }
}

async function loadLocalCameras(file) {
  if (!file) return;
  if (!cloud) { message('Primero abrí la nube PLY correspondiente.'); return; }
  const sequence = loadSequence;
  const selectedCloud = cloud;
  busy(true, 'Leyendo posiciones de cámaras…');
  try {
    const cameras = parseCameras(await file.arrayBuffer(), file.name);
    if (sequence !== loadSequence || cloud !== selectedCloud) return;
    displayCloud(cameras); message();
  } catch (error) { if (sequence === loadSequence) message(error.message); }
  finally { if (sequence === loadSequence) busy(false); }
}

async function init() {
  try { viewer = new PointViewer($('scene'), frame); }
  catch (error) { message(error.message); return; }
  $('scene').addEventListener('viewer-error', event => message(event.detail));
  $('reconstruction').addEventListener('change', event => loadReconstruction(event.target.value));
  $('open-ply').addEventListener('click', () => $('ply-file').click());
  $('open-cameras').addEventListener('click', () => $('camera-file').click());
  $('ply-file').addEventListener('change', event => { loadLocalPLY(event.target.files[0]); event.target.value = ''; });
  $('camera-file').addEventListener('change', event => { loadLocalCameras(event.target.files[0]); event.target.value = ''; });
  $('clip').addEventListener('change', updateCrop);
  $('radius').addEventListener('input', event => {
    radius = viewer.maxRadius * (Number(event.target.value) / 1000) ** 2;
    $('radius-value').value = Number(radius.toPrecision(7)); updateCrop();
  });
  $('radius-value').addEventListener('input', event => {
    const value = event.target.valueAsNumber;
    if (!Number.isFinite(value)) return;
    radius = Math.max(0, Math.min(viewer.maxRadius, value));
    $('radius').value = viewer.maxRadius ? Math.sqrt(radius / viewer.maxRadius) * 1000 : 0;
    updateCrop();
  });
  $('radius-value').addEventListener('change', () => { $('radius-value').value = Number(radius.toPrecision(7)); });
  $('restore').addEventListener('click', () => {
    $('clip').checked = false; radius = viewer.maxRadius;
    $('radius').value = 1000; $('radius-value').value = Number(radius.toPrecision(7)); updateCrop();
  });
  $('sphere').addEventListener('change', event => { viewer.showSphere = event.target.checked; viewer.invalidate(); });
  $('show-cameras').addEventListener('change', event => { viewer.showCameras = event.target.checked; viewer.invalidate(); });
  $('show-center').addEventListener('change', event => { viewer.showCenter = event.target.checked; viewer.invalidate(); });
  $('point-size').addEventListener('input', event => {
    viewer.pointSize = Number(event.target.value); $('point-size-label').textContent = `${decimal(viewer.pointSize)} px`; viewer.invalidate();
  });
  $('fit').addEventListener('click', () => viewer.fit());
  $('reset-view').addEventListener('click', () => { if (cloud) viewer.fit(true); });
  let dragDepth = 0;
  $('viewport').addEventListener('dragenter', event => { event.preventDefault(); dragDepth++; $('drop-overlay').hidden = false; });
  $('viewport').addEventListener('dragover', event => event.preventDefault());
  $('viewport').addEventListener('dragleave', () => { if (--dragDepth <= 0) { dragDepth = 0; $('drop-overlay').hidden = true; } });
  $('viewport').addEventListener('drop', event => {
    event.preventDefault(); dragDepth = 0; $('drop-overlay').hidden = true;
    const file = Array.from(event.dataTransfer.files).find(file => file.name.toLowerCase().endsWith('.ply'));
    if (file) loadLocalPLY(file); else message('Arrastrá un archivo con extensión .ply.');
  });
  try {
    const files = await requestJSON('/api/reconstructions');
    const select = $('reconstruction'); select.replaceChildren(new Option('Seleccionar reconstrucción…', ''));
    for (const file of files) select.add(new Option(file.name, file.id));
    const preferred = files[0];
    if (preferred) { select.value = preferred.id; await loadReconstruction(preferred.id); }
  } catch (error) {
    $('reconstruction').replaceChildren(new Option('Sin corridas disponibles', ''));
    message(`No se pudo listar las reconstrucciones. Podés abrir un .ply local. ${error.message}`);
  }
}

init();
