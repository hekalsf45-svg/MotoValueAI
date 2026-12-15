
// ==========================================
// MOTOVALUE AI - FRONTEND FINAL
// Dataset: 499 data kandidat iklan
// Model: Random Forest Regression
// ==========================================

const API = {
    options: "/api/options",
    predict: "/api/predict",
    history: "/api/history",
    evaluation: "/api/evaluation",
    analytics: "/api/analytics",
    evaluationPoints: "/api/evaluation-points"
};

let motorOptions = {};
let importanceChart = null;
let actualPredictedChart = null;

// ==========================================
// INITIALIZATION
// ==========================================

document.addEventListener("DOMContentLoaded", async () => {
    initializeIcons();
    initializeNavigation();
    initializeYearOptions();
    initializeForm();

    await Promise.all([
        loadMotorOptions(),
        loadHistory(),
        loadEvaluation(),
        loadActualPredictedChart()
    ]);
});

function initializeIcons() {
    if (window.lucide) {
        lucide.createIcons();
    }
}

// ==========================================
// NAVIGATION
// ==========================================

function initializeNavigation() {
    document.querySelectorAll(".nav-item").forEach(item => {
        item.addEventListener("click", event => {
            event.preventDefault();
            showPage(item.dataset.page);
        });
    });
}

function showPage(pageId) {
    const target = document.getElementById(pageId);

    if (!target) {
        console.error("Halaman tidak ditemukan:", pageId);
        return;
    }

    document.querySelectorAll(".page-section").forEach(section => {
        section.classList.remove("active");
    });

    document.querySelectorAll(".nav-item").forEach(item => {
        item.classList.remove("active");
    });

    target.classList.add("active");

    const activeMenu = document.querySelector(
        `.nav-item[data-page="${pageId}"]`
    );

    if (activeMenu) {
        activeMenu.classList.add("active");
    }

    const pageNames = {
        dashboard: "Dashboard",
        estimasi: "Estimasi Harga",
        riwayat: "Riwayat Estimasi",
        "model-ai": "Tentang Model AI"
    };

    const pageTitle = document.getElementById("page-title");
    const breadcrumb = document.getElementById("breadcrumb-page");

    if (pageTitle) {
        pageTitle.textContent =
            pageId === "dashboard"
                ? "Dashboard Overview"
                : pageNames[pageId] || "MotoValue AI";
    }

    if (breadcrumb) {
        breadcrumb.textContent = pageNames[pageId] || "Dashboard";
    }

    if (pageId === "riwayat") {
        loadHistory();
    }

    if (pageId === "model-ai") {
        loadEvaluation();
        loadActualPredictedChart();
    }

    window.scrollTo({
        top: 0,
        behavior: "smooth"
    });

    initializeIcons();
}

// ==========================================
// YEAR OPTIONS
// ==========================================

function initializeYearOptions() {
    const yearSelect = document.getElementById("tahun");

    if (!yearSelect) return;

    const currentYear = new Date().getFullYear();

    yearSelect.innerHTML = '<option value="">Pilih Tahun</option>';

    for (let year = currentYear; year >= 2011; year--) {
        const option = document.createElement("option");
        option.value = year;
        option.textContent = year;
        yearSelect.appendChild(option);
    }
}

// ==========================================
// MOTOR OPTIONS
// ==========================================

async function loadMotorOptions() {
    const brandSelect = document.getElementById("merek");
    const modelSelect = document.getElementById("model");
    const ccInput = document.getElementById("cc");

    if (!brandSelect || !modelSelect || !ccInput) return;

    try {
        const response = await fetch(API.options);

        if (!response.ok) {
            throw new Error("Gagal mengambil daftar motor.");
        }

        motorOptions = await response.json();

        brandSelect.addEventListener("change", () => {
            const brand = brandSelect.value;

            modelSelect.innerHTML =
                '<option value="">Pilih Model</option>';

            modelSelect.disabled = !brand;
            ccInput.value = "";

            if (!brand || !motorOptions[brand]) return;

            Object.entries(motorOptions[brand]).forEach(([model, cc]) => {
                const option = document.createElement("option");

                option.value = model;
                option.textContent = model;

                modelSelect.appendChild(option);
            });
        });

        modelSelect.addEventListener("change", () => {
            const brand = brandSelect.value;
            const model = modelSelect.value;

            ccInput.value =
                brand && model && motorOptions[brand]?.[model]
                    ? motorOptions[brand][model] + " CC"
                    : "";
        });

    } catch (error) {
        console.error(error);
        showMessage(
            "Gagal memuat pilihan motor. Periksa server Flask."
        );
    }
}

// ==========================================
// PREDICTION FORM
// ==========================================

function initializeForm() {
    const form = document.getElementById("prediction-form");

    if (!form) return;

    form.addEventListener("submit", async event => {
        event.preventDefault();
        await calculatePrediction();
    });
}

function formatRupiah(value) {
    return new Intl.NumberFormat("id-ID", {
        style: "currency",
        currency: "IDR",
        maximumFractionDigits: 0
    }).format(Number(value) || 0);
}

function formatNumber(value) {
    return new Intl.NumberFormat("id-ID").format(
        Number(value) || 0
    );
}

// ==========================================
// FINAL MODEL PREDICTION
// ==========================================

async function calculatePrediction() {
    const button = document.getElementById("predict-button");

    if (!button) return;

    const payload = {
        merek: document.getElementById("merek").value,
        model: document.getElementById("model").value,
        tahun: Number(document.getElementById("tahun").value),
        kilometer: Number(document.getElementById("kilometer").value),
        transmisi: document.getElementById("transmisi").value
    };

    if (
        !payload.merek ||
        !payload.model ||
        !payload.tahun ||
        !Number.isFinite(payload.kilometer) ||
        payload.kilometer < 0
    ) {
        showMessage("Mohon lengkapi semua data kendaraan.");
        return;
    }

    button.disabled = true;
    button.textContent = "Memproses estimasi...";

    try {
        const response = await fetch(API.predict, {
            method: "POST",
            headers: {
                "Content-Type": "application/json"
            },
            body: JSON.stringify(payload)
        });

        const result = await response.json();

        if (!response.ok || !result.success) {
            throw new Error(
                result.message || "Estimasi gagal dilakukan."
            );
        }

        // Menampilkan hasil model final
        displayResult(result);

        // Memperbarui riwayat
        await loadHistory();

        // Menampilkan peringatan jika ada
        if (result.peringatan_model) {
            showMessage(result.peringatan_model);
        }

    } catch (error) {
        console.error("Prediction error:", error);

        showMessage(
            error.message || "Terjadi kesalahan pada server."
        );

    } finally {
        button.disabled = false;

        button.innerHTML =
            '<i data-lucide="calculator"></i> Hitung Estimasi Harga';

        initializeIcons();
    }
}

// ==========================================
// DISPLAY PREDICTION RESULT
// ==========================================

function displayResult(result) {
    const placeholder = document.getElementById("result-placeholder");
    const content = document.getElementById("result-content");

    if (placeholder) {
        placeholder.classList.add("hidden");
    }

    if (content) {
        content.classList.remove("hidden");
    }

    document.getElementById("result-price").textContent =
        formatRupiah(result.harga_estimasi);

    document.getElementById("result-range").textContent =
        `${formatRupiah(result.rentang_bawah)} - ${formatRupiah(result.rentang_atas)}`;

    document.getElementById("result-brand").textContent =
        result.merek;

    document.getElementById("result-model").textContent =
        result.model;

    document.getElementById("result-year").textContent =
        result.tahun;

    document.getElementById("result-km").textContent =
        formatNumber(result.kilometer) + " KM";

    const warning = result.peringatan_model ||
        `Status data: ${result.status_data || "belum diketahui"}. Hasil bukan jaminan harga transaksi pasar.`;

    document.getElementById("result-warning-text").textContent =
        warning;

    initializeIcons();
}

// ==========================================
// PREDICTION HISTORY
// ==========================================

async function loadHistory() {
    const historyBody = document.getElementById("history-body");

    try {
        const response = await fetch(API.history);

        if (!response.ok) {
            throw new Error("Gagal mengambil riwayat.");
        }

        const data = await response.json();

        if (!data.success) {
            throw new Error("Respons riwayat tidak valid.");
        }

        const totalElement = document.getElementById("total-estimasi");

        if (totalElement) {
            totalElement.textContent = formatNumber(
                data.history.length
            );
        }

        if (!historyBody) return;

        if (!data.history.length) {
            historyBody.innerHTML =
                '<tr><td colspan="5" class="empty-table">Belum ada riwayat estimasi.</td></tr>';

            return;
        }

        historyBody.innerHTML = data.history.map(item => `
            <tr>
                <td>${escapeHTML(item.waktu)}</td>
                <td>
                    <strong>
                        ${escapeHTML(item.merek)}
                        ${escapeHTML(item.model)}
                    </strong>
                </td>
                <td>${escapeHTML(item.tahun)}</td>
                <td>${formatNumber(item.kilometer)} KM</td>
                <td>
                    <strong>${formatRupiah(item.harga_estimasi)}</strong>
                </td>
            </tr>
        `).join("");

    } catch (error) {
        console.error("History error:", error);

        if (historyBody) {
            historyBody.innerHTML =
                '<tr><td colspan="5" class="empty-table">Riwayat belum dapat dimuat.</td></tr>';
        }
    }
}

// ==========================================
// MODEL EVALUATION
// ==========================================

async function loadEvaluation() {
    const statusBox = document.getElementById("evaluation-status");

    if (!statusBox) return;

    try {
        const response = await fetch(API.evaluation);
        const data = await response.json();

        if (!response.ok || !data.success) {
            throw new Error(
                data.message || "Evaluasi model tidak tersedia."
            );
        }

        const e = data.evaluation;

        // Evaluation metrics
        document.getElementById("metric-mae").textContent =
            formatRupiah(e.mae);

        document.getElementById("metric-rmse").textContent =
            formatRupiah(e.rmse);

        document.getElementById("metric-r2").textContent =
            `${Number(e.r2_percent ?? (e.r2 * 100)).toFixed(2)}%`;

        document.getElementById("metric-total").textContent =
            formatNumber(e.total_data);

        document.getElementById("metric-split").textContent =
            `${formatNumber(e.training_samples)} training • ${formatNumber(e.testing_samples)} testing`;

        // Dashboard
        document.getElementById("dashboard-total-data").textContent =
            `${formatNumber(e.total_data)} Data`;

        document.getElementById("dashboard-r2").textContent =
            `${Number(e.r2_percent ?? (e.r2 * 100)).toFixed(2)}%`;

        document.getElementById("dashboard-trees").textContent =
            `${formatNumber(e.n_estimators)} Decision Trees`;

        document.getElementById("dashboard-trees-detail").textContent =
            formatNumber(e.n_estimators);

        document.getElementById("dashboard-training").textContent =
            `${Math.round(Number(e.training_samples) / Number(e.total_data) * 100)}% (${formatNumber(e.training_samples)})`;

        document.getElementById("dashboard-testing").textContent =
            `${Math.round(Number(e.testing_samples) / Number(e.total_data) * 100)}% (${formatNumber(e.testing_samples)})`;

        document.getElementById("dashboard-dataset-status").textContent =
            e.dataset_status || "Status tidak tersedia";

        document.getElementById("dashboard-status-detail").textContent =
            e.dataset_status || "—";

        // Model information
        document.getElementById("model-tree-count").textContent =
            formatNumber(e.n_estimators);

        document.getElementById("model-training-count").textContent =
            formatNumber(e.training_samples);

        document.getElementById("model-testing-count").textContent =
            formatNumber(e.testing_samples);

        document.getElementById("model-year-range").textContent =
            Array.isArray(e.training_year_range)
                ? e.training_year_range.join("–")
                : "—";

        document.getElementById("model-caveat").textContent =
            e.note ||
            "Interpretasikan metrik berdasarkan sumber dan kualitas dataset.";

        // Dataset status
        const datasetStatus = String(
            e.dataset_status || ""
        ).toUpperCase();

        const isSynthetic = datasetStatus.includes("SINTETIS");

        statusBox.className =
            `model-status-banner ${isSynthetic ? "warning" : "success"}`;

        statusBox.innerHTML = `
            <i data-lucide="${isSynthetic ? "alert-triangle" : "check-circle"}"></i>
            <span>
                <strong>${escapeHTML(e.dataset_status || "Status dataset tidak diketahui")}</strong>
                — ${escapeHTML(e.note || "Evaluasi berhasil dimuat.")}
            </span>
        `;

        // Feature importance
        renderImportanceChart(e.feature_importance || []);

        initializeIcons();

    } catch (error) {
        console.error("Evaluation error:", error);

        statusBox.className = "model-status-banner warning";
        statusBox.textContent = error.message;

        initializeIcons();
    }
}

// ==========================================
// FEATURE IMPORTANCE CHART
// ==========================================

function renderImportanceChart(features) {
    const canvas = document.getElementById("importance-chart");

    if (!canvas || !window.Chart) return;

    const sorted = [...features].sort(
        (a, b) => Number(b.importance) - Number(a.importance)
    );

    if (importanceChart) {
        importanceChart.destroy();
    }

    importanceChart = new Chart(canvas, {
        type: "bar",

        data: {
            labels: sorted.map(item =>
                String(item.fitur).toUpperCase()
            ),

            datasets: [{
                label: "Feature Importance",
                data: sorted.map(item =>
                    Number(item.importance)
                ),
                backgroundColor: "#3975e8",
                borderRadius: 6,
                maxBarThickness: 30
            }]
        },

        options: {
            indexAxis: "y",
            responsive: true,
            maintainAspectRatio: false,

            plugins: {
                legend: {
                    display: false
                }
            },

            scales: {
                x: {
                    beginAtZero: true,
                    max: 100,
                    ticks: {
                        callback: value => value + "%"
                    }
                },

                y: {
                    grid: {
                        display: false
                    }
                }
            }
        }
    });
}

// ==========================================
// ACTUAL VS PREDICTED CHART
// ==========================================

async function loadActualPredictedChart() {
    const note = document.getElementById("prediction-chart-note");
    const canvas = document.getElementById("actual-predicted-chart");

    if (!canvas || !window.Chart) return;

    try {
        const response = await fetch(API.evaluationPoints);

        if (response.status === 404) {
            if (note) {
                note.textContent =
                    "Data grafik aktual vs prediksi belum tersedia. Metrik evaluasi dan Feature Importance tetap aktif.";
            }
            return;
        }

        const data = await response.json();

        if (!response.ok || !data.success) {
            throw new Error(
                data.message || "Data grafik tidak tersedia."
            );
        }

        if (actualPredictedChart) {
            actualPredictedChart.destroy();
        }

        actualPredictedChart = new Chart(canvas, {
            type: "scatter",

            data: {
                datasets: [
                    {
                        label: "Prediksi",

                        data: data.points.map(point => ({
                            x: Number(point.aktual),
                            y: Number(point.prediksi)
                        })),

                        backgroundColor: "#3975e8",
                        pointRadius: 4
                    },

                    {
                        type: "line",
                        label: "Garis ideal",

                        data: data.reference_line.map(point => ({
                            x: Number(point.x),
                            y: Number(point.y)
                        })),

                        borderColor: "#16a36a",
                        borderDash: [6, 5],
                        pointRadius: 0,
                        borderWidth: 2
                    }
                ]
            },

            options: {
                responsive: true,
                maintainAspectRatio: false,

                plugins: {
                    legend: {
                        position: "bottom"
                    }
                },

                scales: {
                    x: {
                        type: "linear",
                        title: {
                            display: true,
                            text: "Harga Aktual (Rp)"
                        },
                        ticks: {
                            callback: value =>
                                "Rp" + formatNumber(value)
                        }
                    },

                    y: {
                        title: {
                            display: true,
                            text: "Harga Prediksi (Rp)"
                        },
                        ticks: {
                            callback: value =>
                                "Rp" + formatNumber(value)
                        }
                    }
                }
            }
        });

        if (note) {
            note.textContent =
                "Setiap titik mewakili satu sampel pada data testing.";
        }

    } catch (error) {
        console.error("Actual vs predicted chart error:", error);

        if (note) {
            note.textContent =
                "Grafik aktual vs prediksi belum dapat dimuat: " +
                error.message;
        }
    }
}

// ==========================================
// HTML SAFETY
// ==========================================

function escapeHTML(value) {
    return String(value).replace(/[&<>"']/g, character => ({
        "&": "&amp;",
        "<": "&lt;",
        ">": "&gt;",
        '"': "&quot;",
        "'": "&#039;"
    })[character]);
}

// ==========================================
// MESSAGE
// ==========================================

function showMessage(message) {
    alert(message);
}
