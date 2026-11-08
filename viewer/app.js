/** Interfaz de selección de archivos, navegación y recorte esférico. */
import { parsePLY, parseCameras, validateCameras } from './formats.js';
import { PointViewer } from './renderer.js';

const $ = id => document.getElementById(id);
const number = value => new Intl.NumberFormat('es-AR', { maximumFractionDigits: 0 }).format(value);
const decimal = value => new Intl.NumberFormat('es-AR', { maximumFractionDigits: 3 }).format(value);
let viewer, cloud = null, positions = [], currentName = '', currentSubtitle = '', radius = 0, loadSequence = 0;
let frameTimes = [], lastFrame = 0, idleTimer, loading = false;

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
  loading = value;
  if (value) selectCenter(false);
  $('loading').hidden = !value; $('loading-label').textContent = text;
  $('open-cameras').disabled = value;
  $('pick-center').disabled = value || !cloud || positions.length > 0;
  for (const id of ['navigate-rotate', 'navigate-pan', 'reset-view']) $(id).disabled = value || !cloud;
  $('viewport').setAttribute('aria-busy', String(value));
}

function selectCenter(enabled) {
  viewer.cancelNavigation?.();
  viewer.selectingCenter = enabled;
  $('scene').classList.toggle('picking-center', enabled);
  $('pick-center').setAttribute('aria-pressed', String(enabled));
  $('pick-center').textContent = enabled ? 'Cancelar selección' : viewer.hasCenter && !positions.length ? 'Cambiar centro con el mouse' : 'Elegir centro con el mouse';
  $('pick-center-hint').hidden = !enabled;
  updateNavigation();
  if (enabled) { message(); $('scene').focus(); }
}

function updateNavigation(active = false, mode = viewer.navigationMode) {
  const pan = mode === 'pan';
  $('navigate-rotate').setAttribute('aria-pressed', String(viewer.navigationMode !== 'pan'));
  $('navigate-pan').setAttribute('aria-pressed', String(viewer.navigationMode === 'pan'));
  $('scene').classList.toggle('mode-pan', pan);
  $('scene').classList.toggle('is-dragging', active);
  $('navigation-controls').classList.toggle('is-dragging', active);
  const help = active
    ? pan ? 'Desplazando: la nube sigue el mouse. Soltá para terminar.' : 'Rotando alrededor del centro. ↔ giro · ↕ inclinación. Soltá para terminar.'
    : viewer.selectingCenter ? `Clic en un punto: elegir centro. Arrastrar: ${pan ? 'desplazar' : 'rotar'}. Esc: cancelar.`
    : pan ? 'Arrastrá para mover la nube hacia donde llevás el mouse.' : 'Arrastrá para girar alrededor del centro. ↔ giro · ↕ inclinación.';
  if ($('navigation-help').textContent !== help) $('navigation-help').textContent = help;
}

/** Sin poses, un centro elegido en la nube habilita los mismos controles de recorte. */
function updateCenterControls() {
  selectCenter(false);
  radius = viewer.maxRadius;
  $('clip').checked = false;
  for (const id of ['clip', 'sphere', 'restore']) $(id).disabled = !viewer.hasCenter;
  $('pick-center').hidden = positions.length > 0;
  $('pick-center').disabled = loading || !cloud || positions.length > 0;
  $('radius').value = 1000;
  $('radius-value').value = Number(radius.toPrecision(7));
  $('radius-value').max = radius;
  $('center-title').textContent = positions.length ? 'CENTRO DE LAS CÁMARAS' : 'CENTRO DE RECORTE';
  $('centroid').textContent = viewer.hasCenter ? viewer.center.map(value => decimal(value)).join('  /  ') : 'Sin centro seleccionado';
  $('camera-count').textContent = positions.length ? `Promedio de ${number(positions.length)} posiciones registradas`
    : viewer.hasCenter ? 'Centro elegido manualmente en la nube' : 'Elegí un centro con el mouse para habilitar el recorte.';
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
  updateCenterControls();
  $('file-title').textContent = currentName;
  $('file-subtitle').textContent = `${number(cloud.count)} puntos · ${currentSubtitle}`;
  $('empty').hidden = true;
  $('navigation-controls').hidden = false;
  $('sphere').checked = viewer.showSphere;
  $('fit').disabled = false;
  updateCrop();
}

function updateCrop() {
  if (!cloud) return;
  const enabled = $('clip').checked && viewer.hasCenter;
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
    if (cameraResult.error) message(`${cameraResult.error.message} También podés elegir un centro con el mouse para recortar.`);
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
    message('PLY abierto. Usá «Elegir centro con el mouse» para recortar, o cargá las poses con «Cámaras…».');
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
  for (const [id, mode] of [['navigate-rotate', 'rotate'], ['navigate-pan', 'pan']]) {
    $(id).addEventListener('click', () => {
      viewer.cancelNavigation(); viewer.navigationMode = mode; updateNavigation(); $('scene').focus();
    });
  }
  $('scene').addEventListener('viewer-navigation', event => {
    const { active, mode, startX, startY, x, y } = event.detail;
    updateNavigation(active, mode);
    $('drag-feedback').hidden = !active;
    if (!active) return;
    const rect = $('scene').getBoundingClientRect();
    $('drag-feedback').classList.toggle('is-panning', mode === 'pan');
    $('drag-origin').style.left = $('drag-trail').style.left = `${startX - rect.left}px`;
    $('drag-origin').style.top = $('drag-trail').style.top = `${startY - rect.top}px`;
    $('drag-trail').style.width = `${Math.hypot(x - startX, y - startY)}px`;
    $('drag-trail').style.transform = `rotate(${Math.atan2(y - startY, x - startX)}rad)`;
    $('drag-pointer').style.left = `${x - rect.left}px`;
    $('drag-pointer').style.top = `${y - rect.top}px`;
  });
  $('pick-center').addEventListener('click', () => selectCenter(!viewer.selectingCenter));
  document.addEventListener('keydown', event => {
    if (event.key === 'Escape' && viewer.selectingCenter) { selectCenter(false); message(); }
  });
  $('scene').addEventListener('viewer-center-picked', event => {
    if (!viewer.selectingCenter || loading || positions.length) return;
    if (!event.detail) { message('No hay un punto cerca del clic. Hacé clic sobre la nube para elegir el centro.'); return; }
    viewer.setCenter(event.detail);
    updateCenterControls();
    $('clip').checked = true;
    updateCrop();
    message('Centro seleccionado. Ajustá el radio para recortar la nube.');
  });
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
