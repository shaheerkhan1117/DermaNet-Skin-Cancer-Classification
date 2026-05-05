document.addEventListener("DOMContentLoaded", () => {
    console.log("🚀 DermaNet.ai Professional Dashboard initialized");

    let scanHistory = [];

    // ── DOM Elements ─────────────────────────────────────────────
    const elements = {
        // Navigation
        navItems: document.querySelectorAll(".nav-item"),
        tabContents: document.querySelectorAll(".tab-content"),
        
        // System Status
        statusIndicator: document.getElementById('status-text'),
        pulse: document.querySelector('.pulse'),
        deviceInfo: document.getElementById('device-info'),
        
        // Upload
        dropZone: document.getElementById("drop-zone"),
        fileInput: document.getElementById("file-input"),
        previewBox: document.getElementById("preview-box"),
        previewImg: document.getElementById("preview-img"),
        btnRemove: document.getElementById("btn-remove"),
        btnAnalyze: document.getElementById("btn-analyze"),
        scanningOverlay: document.getElementById("scanning-overlay"),
        
        // Results
        resultPlaceholder: document.getElementById("result-placeholder"),
        resultSection: document.getElementById("result-section"),
        diagName: document.getElementById("diag-name"),
        diagConf: document.getElementById("diag-conf"),
        diagDesc: document.getElementById("diag-desc"),
        diagAdvice: document.getElementById("diag-advice"),
        riskBadge: document.getElementById("risk-badge"),
        imgOriginal: document.getElementById("img-original"),
        imgHeatmap: document.getElementById("img-heatmap"),
        probBars: document.getElementById("prob-bars"),
        btnReset: document.getElementById("btn-reset"),
        
        // Ground Truth
        gtBox: document.getElementById("gt-box"),
        gtValue: document.getElementById("gt-value"),
        gtIcon: document.getElementById("gt-icon"),

        // History
        historyContainer: document.getElementById("history-container"),

        // Report
        btnExport: document.getElementById("btn-export-pdf")
    };

    // ── System Health Polling ────────────────────────────────────
    async function checkSystemStatus() {
        try {
            const res = await fetch('/status');
            const data = await res.json();
            
            if (elements.statusIndicator) {
                elements.statusIndicator.innerText = data.model_loaded ? 'Neural Engine: Optimized' : 'Simulation Mode Active';
                elements.pulse.style.background = data.model_loaded ? 'var(--success)' : 'var(--warning)';
                elements.deviceInfo.innerText = data.device;
            }
        } catch (e) {
            if (elements.statusIndicator) elements.statusIndicator.innerText = 'Service Offline';
        }
    }
    checkSystemStatus();
    setInterval(checkSystemStatus, 15000);

    // ── Tab Navigation ───────────────────────────────────────────
    elements.navItems.forEach(item => {
        item.addEventListener("click", () => {
            const tabId = item.getAttribute("data-tab");
            
            elements.navItems.forEach(nav => nav.classList.remove("active"));
            item.classList.add("active");
            
            elements.tabContents.forEach(content => {
                content.classList.remove("active");
                if (content.id === `tab-${tabId}`) content.classList.add("active");
            });

            if (tabId === "history") fetchHistory();
        });
    });

    // ── File Upload Handlers ─────────────────────────────────────
    elements.dropZone.addEventListener("click", () => elements.fileInput.click());
    elements.fileInput.addEventListener("change", (e) => {
        if (e.target.files.length > 0) handleFile(e.target.files[0]);
    });

    ["dragenter", "dragover"].forEach(event => {
        elements.dropZone.addEventListener(event, (e) => {
            e.preventDefault();
            elements.dropZone.classList.add("drag-over");
        });
    });

    ["dragleave", "drop"].forEach(event => {
        elements.dropZone.addEventListener(event, (e) => {
            e.preventDefault();
            elements.dropZone.classList.remove("drag-over");
            if (event === "drop") handleFile(e.dataTransfer.files[0]);
        });
    });

    function handleFile(file) {
        if (!file.type.startsWith("image/")) {
            alert("Error: Unsupported format. Please upload a clinical image.");
            return;
        }

        const reader = new FileReader();
        reader.onload = (e) => {
            elements.previewImg.src = e.target.result;
            elements.dropZone.style.display = "none";
            elements.previewBox.style.display = "block";
            elements.btnAnalyze.disabled = false;
        };
        reader.readAsDataURL(file);
        window.selectedFile = file;
    }

    elements.btnRemove.addEventListener("click", () => resetUploader());

    function resetUploader() {
        elements.fileInput.value = "";
        elements.previewBox.style.display = "none";
        elements.dropZone.style.display = "block";
        elements.btnAnalyze.disabled = true;
        window.selectedFile = null;
    }

    // ── Inference Execution ──────────────────────────────────────
    elements.btnAnalyze.addEventListener("click", async () => {
        if (!window.selectedFile) return;

        elements.btnAnalyze.disabled = true;
        elements.scanningOverlay.style.display = "block";
        elements.resultPlaceholder.style.display = "none";
        elements.resultSection.style.display = "none";

        const formData = new FormData();
        formData.append("image", window.selectedFile);

        try {
            const response = await fetch("/predict", {
                method: "POST",
                body: formData
            });
            const data = await response.json();

            if (data.success) {
                // Persistent ID and Time from server
                displayResults(data);
            } else {
                alert("Neural analysis failed: " + data.error);
                elements.resultPlaceholder.style.display = "flex";
            }
        } catch (err) {
            alert("Connection error: Unable to reach DermaNet Neural Engine.");
            elements.resultPlaceholder.style.display = "flex";
        } finally {
            elements.scanningOverlay.style.display = "none";
            elements.btnAnalyze.disabled = false;
        }
    });

    function displayResults(data) {
        const pred = data.prediction;
        elements.diagName.innerText = pred.name;
        elements.diagConf.innerText = `${pred.confidence}% Diagnostic Confidence Score`;
        elements.diagDesc.innerText = pred.description;
        elements.diagAdvice.innerText = pred.risk_advice;
        
        elements.riskBadge.innerText = `${pred.risk_level} Risk`;
        elements.riskBadge.className = `risk-badge ${pred.risk_level}`;
        const banner = document.getElementById("diagnosis-banner");
        banner.className = `diagnosis-banner ${pred.risk_level}`;

        elements.imgOriginal.src = `data:image/jpeg;base64,${data.images.original}`;
        elements.imgHeatmap.src = `data:image/jpeg;base64,${data.images.heatmap}`;

        if (data.ground_truth) {
            elements.gtBox.style.display = "flex";
            elements.gtValue.innerText = data.ground_truth.name;
            elements.gtIcon.innerHTML = data.ground_truth.is_correct 
                ? '<span class="material-icons-round" style="color: #fff;">check_circle</span>' 
                : '<span class="material-icons-round" style="color: #fff;">cancel</span>';
        } else {
            elements.gtBox.style.display = "none";
        }

        elements.probBars.innerHTML = "";
        data.top3.forEach(item => {
            const row = document.createElement("div");
            row.className = "prob-row";
            row.innerHTML = `
                <div class="prob-info">${item.name}</div>
                <div class="prob-track"><div class="prob-fill" style="width: 0%"></div></div>
                <span class="prob-pct">${item.probability}%</span>
            `;
            elements.probBars.appendChild(row);
            setTimeout(() => row.querySelector(".prob-fill").style.width = `${item.probability}%`, 150);
        });

        elements.resultSection.style.display = "block";
        elements.resultSection.scrollIntoView({ behavior: "smooth" });

        // Populate Clinical Report Template
        document.getElementById("report-patient-id").innerText = pred.patient_id;
        document.getElementById("report-timestamp").innerText = pred.timestamp;
        document.getElementById("report-diag-name").innerText = pred.name;
        document.getElementById("report-diag-conf").innerText = `${pred.confidence}% Neural Confidence`;
        document.getElementById("report-risk-level").innerText = pred.risk_level;
        document.getElementById("report-risk-level").className = `risk-badge ${pred.risk_level}`;
        document.getElementById("report-diag-advice").innerText = pred.risk_advice;
        document.getElementById("report-diag-desc").innerText = pred.description;
        document.getElementById("report-img-orig").src = `data:image/jpeg;base64,${data.images.original}`;
        document.getElementById("report-img-heat").src = `data:image/jpeg;base64,${data.images.heatmap}`;
    }

    async function fetchHistory() {
        try {
            const res = await fetch('/history');
            const data = await res.json();
            if (data.success) {
                scanHistory = data.history;
                renderHistory();
            }
        } catch (e) {
            console.error("Failed to fetch history", e);
        }
    }

    function renderHistory() {
        if (scanHistory.length === 0) {
            elements.historyContainer.innerHTML = `
                <div class="card" style="text-align: center; padding: 5rem 2rem; border-style: dashed; opacity: 0.6;">
                    <span class="material-icons-round" style="font-size: 4rem; margin-bottom: 1.5rem;">folder_open</span>
                    <h3>No Records Found</h3>
                    <p>Clinical history is empty. Perform an analysis to store data.</p>
                </div>
            `;
            return;
        }

        elements.historyContainer.innerHTML = scanHistory.map(item => `
            <div class="history-card fade-in">
                <img src="data:image/jpeg;base64,${item.image}" style="width: 70px; height: 70px; border-radius: 12px; object-fit: cover; border: 2px solid var(--bg);">
                <div style="flex: 1;">
                    <h4 style="margin-bottom: 4px; font-size: 1.1rem;">${item.name}</h4>
                    <span style="font-size: 0.85rem; color: var(--text-sub); font-weight: 600;">
                        ${item.patient_id} • ${item.timestamp} • ${item.confidence}% Confidence
                    </span>
                </div>
                <div class="risk-badge ${item.risk_level}" style="font-size: 0.75rem;">${item.risk_level}</div>
            </div>
        `).join("");
    }

    elements.btnReset.addEventListener("click", () => {
        resetUploader();
        elements.resultSection.style.display = "none";
        elements.resultPlaceholder.style.display = "flex";
        window.scrollTo({ top: 0, behavior: "smooth" });
    });

    elements.btnExport.addEventListener("click", () => {
        window.print();
    });
});