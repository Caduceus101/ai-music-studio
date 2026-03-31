const $ = (s) => document.querySelector(s);
let trainInterval = null;

document.addEventListener("DOMContentLoaded", () => {
    loadCheckpoints();
});

function switchTab(name) {
    document.querySelectorAll('.tab-btn').forEach(b => b.classList.remove('active'));
    event.target.classList.add('active');
    document.querySelectorAll('.tab-content').forEach(c => c.classList.remove('active'));
    $(`#tab-${name}`).classList.add('active');
}

async function loadCheckpoints() {
    const res = await fetch('/checkpoints');
    const data = await res.json();
    const sel = $('#checkpointSelector');
    sel.innerHTML = data.models.map(m => `<option value="${m}" ${m === data.active ? 'selected' : ''}>${m}</option>`).join('');
}

function setPreset(genre) {
    const p = $('#prompt');
    if(genre === 'Rock') p.value = "Aggressive hard rock with heavy distorted guitar and intense drums";
    if(genre === 'Electronic') p.value = "Cyberpunk EDM synthwave, fast tempo, heavy bass";
    if(genre === 'Pop') p.value = "Upbeat happy pop song with piano and soft bass";
}

async function startGeneration() {
    const btn = $('#genBtn');
    const ckpt = $('#checkpointSelector').value;
    const prompt = $('#prompt').value;

    if (!ckpt || !prompt) return alert("Lütfen model seçin ve prompt girin.");

    btn.disabled = true;
    btn.innerHTML = " BESTELENİYOR...";

    try {
        const res = await fetch('/generate', {
            method: 'POST',
            headers: {'Content-Type': 'application/json'},
            body: JSON.stringify({ checkpoint: ckpt, prompt: prompt, duration_sec: parseInt($('#duration').value) })
        });
        const data = await res.json();

        if (data.status === 'success') {
            addTrackCard(data);
        } else {
            alert("Hata: " + data.message);
        }
    } catch(e) {
        alert("Sunucu Bağlantı Hatası!");
    } finally {
        btn.disabled = false;
        btn.innerHTML = "⚡ BESTELE";
    }
}

function addTrackCard(data) {
    const grid = $('#resultsGrid');
    const div = document.createElement('div');
    div.className = 'track-card best-match';
    div.innerHTML = `
        <div class="track-info">
            <h4 style="text-transform: uppercase; color: var(--accent);">${data.genre} <span style="font-size:12px; color:#888">- ${data.bpm} BPM</span></h4>
            <div class="track-meta" style="margin-top:5px;">
                <span class="badge ok">${data.engine}</span>
            </div>
        </div>
        <audio controls src="${data.file}" style="width:100%; margin-top:15px; border-radius: 5px;"></audio>
        <div class="track-actions" style="margin-top:15px;">
            <a href="${data.file}" download class="btn-download"> İNDİR</a>
        </div>
    `;
    grid.prepend(div);
}

// --- EĞİTİM KONTROLÜ ---
async function startTraining() {
    $('#trainBtn').disabled = true;
    $('#trainBtn').innerText = "EĞİTİM DEVAM EDİYOR...";

    await fetch('/train/start', {
        method: 'POST',
        headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({
            path: $('#trainPath').value,
            epochs: parseInt($('#trainEpochs').value),
            batch: parseInt($('#trainBatch').value)
        })
    });

    if(!trainInterval) {
        trainInterval = setInterval(updateTrainStatus, 2000);
    }
}

async function updateTrainStatus() {
    const res = await fetch('/train/status');
    const data = await res.json();

    $('#trainBar').style.width = data.pct + '%';
    if(data.loss) $('#dispLoss').innerText = parseFloat(data.loss).toFixed(4);
    if(data.step) $('#dispStep').innerText = data.step;
    if(data.epoch) $('#dispEpoch').innerText = `${data.epoch} / ${data.total_epochs}`;
    if(data.current_file) $('#currentFileDisplay').innerText = data.current_file;

    if(data.pct >= 100) {
        clearInterval(trainInterval);
        trainInterval = null;
        $('#trainBtn').disabled = false;
        $('#trainBtn').innerText = " EĞİTİMİ BAŞLAT";
        loadCheckpoints(); // Yeni biten modeli listeye ekle
    }
}