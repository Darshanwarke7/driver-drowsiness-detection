const badge = document.getElementById('alert-badge');
const els = {
  ear: document.getElementById('ear-val'),
  mar: document.getElementById('mar-val'),
  perclos: document.getElementById('perclos-val'),
  blink: document.getElementById('blink-val'),
  yawn: document.getElementById('yawn-val'),
  alerts: document.getElementById('alerts-val'),
  fps: document.getElementById('fps'),
};

// --- Web Audio alarm (no external mp3 needed) ---
let audioCtx = null;
let alarmInterval = null;

function ensureAudioContext() {
  if (!audioCtx) {
    audioCtx = new (window.AudioContext || window.webkitAudioContext)();
  }
}

function beep() {
  if (!audioCtx) return;
  const osc = audioCtx.createOscillator();
  const gain = audioCtx.createGain();
  osc.type = 'square';
  osc.frequency.value = 880;
  gain.gain.setValueAtTime(0.15, audioCtx.currentTime);
  osc.connect(gain);
  gain.connect(audioCtx.destination);
  osc.start();
  osc.stop(audioCtx.currentTime + 0.25);
}

function startAlarm() {
  if (alarmInterval) return;
  ensureAudioContext();
  beep();
  alarmInterval = setInterval(beep, 500);
}

function stopAlarm() {
  if (alarmInterval) {
    clearInterval(alarmInterval);
    alarmInterval = null;
  }
}

// Unlock audio context on first user interaction (browser autoplay policy)
document.addEventListener('click', ensureAudioContext, { once: true });

function setBadge(level) {
  badge.className = 'badge ' + level.toLowerCase();
  badge.textContent = level;
}

async function pollStatus() {
  try {
    const res = await fetch('/status');
    const s = await res.json();

    els.ear.textContent = s.ear.toFixed(3);
    els.mar.textContent = s.mar.toFixed(3);
    els.perclos.textContent = (s.perclos * 100).toFixed(1) + '%';
    els.blink.textContent = s.blink_count;
    els.yawn.textContent = s.yawn_count;
    els.alerts.textContent = s.total_alerts;
    els.fps.textContent = 'FPS: ' + s.fps;

    setBadge(s.alert_level);

    if (s.alert_level === 'ALERT') {
      startAlarm();
    } else {
      stopAlarm();
    }
  } catch (e) {
    console.error('status poll failed', e);
  }
}

async function pollHistory() {
  try {
    const res = await fetch('/history');
    const data = await res.json();
    const tbody = document.querySelector('#events-table tbody');
    tbody.innerHTML = '';
    data.events.forEach(ev => {
      const tr = document.createElement('tr');
      const time = new Date(ev.timestamp).toLocaleTimeString();
      tr.innerHTML = `
        <td>${time}</td>
        <td class="type-${ev.event_type}">${ev.event_type}</td>
        <td>${ev.ear !== null ? ev.ear.toFixed(3) : '-'}</td>
        <td>${ev.mar !== null ? ev.mar.toFixed(3) : '-'}</td>
        <td>${ev.perclos !== null ? (ev.perclos * 100).toFixed(1) + '%' : '-'}</td>
      `;
      tbody.appendChild(tr);
    });
  } catch (e) {
    console.error('history poll failed', e);
  }
}

document.getElementById('recalibrate').addEventListener('click', async () => {
  await fetch('/calibrate', { method: 'POST' });
});

setInterval(pollStatus, 400);
setInterval(pollHistory, 5000);
pollStatus();
pollHistory();
