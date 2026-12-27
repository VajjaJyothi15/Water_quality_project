const FEATURES = [
    "pH",
    "Dissolved Oxygen (DO)",
    "Biochemical Oxygen Demand (BOD)",
    "Chemical Oxygen Demand (COD)",
    "Total Dissolved Solids (TDS)",
    "Electrical Conductivity (EC)",
    "Nitrate Nitrogen (NO3-N)",
    "Turbidity"
];

const fields = document.getElementById("fields");

/* =========================================================
   CREATE MANUAL INPUT FIELDS
   ========================================================= */

const MANUAL_INPUTS_KEY = "manualPredictionInputs";
const MANUAL_MODEL_KEY = "selectedManualModel";

function saveManualInputs() {
    try {
        const values = {};
        FEATURES.forEach(function (feature) {
            const input = document.querySelector('[name="' + feature + '"]');
            if (input) {
                values[feature] = input.value;
            }
        });
        localStorage.setItem(MANUAL_INPUTS_KEY, JSON.stringify(values));
    } catch (err) {
        console.warn("Could not save manual inputs:", err);
    }
}

function restoreManualInputs() {
    try {
        const savedModel = localStorage.getItem(MANUAL_MODEL_KEY);
        const manualSelect = document.getElementById("modelSelect");
        if (savedModel && manualSelect) {
            manualSelect.value = savedModel;
        }
        const raw = localStorage.getItem(MANUAL_INPUTS_KEY);
        if (!raw) return;
        const values = JSON.parse(raw);
        if (!values || typeof values !== "object") return;
        FEATURES.forEach(function (feature) {
            const input = document.querySelector('[name="' + feature + '"]');
            if (input && values[feature] !== undefined && values[feature] !== null) {
                input.value = values[feature];
            }
        });
    } catch (err) {
        console.warn("Could not restore manual inputs:", err);
    }
}

FEATURES.forEach(function (feature) {

    const wrapper = document.createElement("div");

    const label = document.createElement("label");
    label.textContent = feature;

    const input = document.createElement("input");

    input.type = "number";
    input.step = "any";
    input.required = true;
    input.name = feature;

    input.addEventListener("input", function () {
        input.setCustomValidity("");
        saveManualInputs();
    });

    wrapper.appendChild(label);
    wrapper.appendChild(input);

    fields.appendChild(wrapper);
});

restoreManualInputs();

const clearManualBtn = document.getElementById("clearManualBtn");
if (clearManualBtn) {
    clearManualBtn.addEventListener("click", function () {
        FEATURES.forEach(function (feature) {
            const input = document.querySelector('[name="' + feature + '"]');
            if (input) {
                input.value = "";
                input.setCustomValidity("");
            }
        });
        localStorage.removeItem(MANUAL_INPUTS_KEY);
        // Clear any standalone manual-input error notice without wiping a submitted prediction result
        const box = document.getElementById("predictionResult");
        if (box && !box.querySelector(".notice.success") && box.querySelector(".notice.error")) {
            box.innerHTML = "";
        }
    });
}


/* =========================================================
   HELPER FUNCTIONS
   ========================================================= */

function escapeHTML(value) {

    if (value === null || value === undefined) {
        return "";
    }

    return String(value)
        .replace(/&/g, "&amp;")
        .replace(/</g, "&lt;")
        .replace(/>/g, "&gt;")
        .replace(/"/g, "&quot;")
        .replace(/'/g, "&#039;");
}


function formatNumber(value, decimals = 4) {

    if (
        value === null ||
        value === undefined ||
        value === "" ||
        Number.isNaN(Number(value))
    ) {
        return "N/A";
    }

    return Number(value).toFixed(decimals);
}


/* =========================================================
   CREATE WQI MODEL COMPARISON TABLE
   ========================================================= */

function createWQIComparison(prediction) {

    const modelNames = [
        "Linear Regression",
        "SVR",
        "Random Forest Regressor",
        "XGBoost Regressor"
    ];

    let html = `
        <div class="model-comparison-card">
            <h3>📊 WQI Model Comparison</h3>

            <div class="table-wrapper">
                <table class="model-table">
                    <thead>
                        <tr>
                            <th>Model</th>
                            <th>Predicted WQI</th>
                            <th>Status</th>
                        </tr>
                    </thead>
                    <tbody>
    `;

    modelNames.forEach(function (modelName) {

        const key = "WQI - " + modelName;

        const value = prediction[key];

        let status = "Unavailable";

        if (
            value !== null &&
            value !== undefined &&
            !Number.isNaN(Number(value))
        ) {

            const wqi = Number(value);

            if (wqi <= 25) {
                status = "Excellent";
            }
            else if (wqi <= 50) {
                status = "Good";
            }
            else if (wqi <= 75) {
                status = "Poor";
            }
            else if (wqi <= 100) {
                status = "Very Poor";
            }
            else {
                status = "Unsuitable for Drinking";
            }
        }

        html += `
            <tr>
                <td><strong>${escapeHTML(modelName)}</strong></td>
                <td>${formatNumber(value, 4)}</td>
                <td>${escapeHTML(status)}</td>
            </tr>
        `;
    });

    html += `
                    </tbody>
                </table>
            </div>
        </div>
    `;

    return html;
}


/* =========================================================
   CREATE POTABILITY MODEL COMPARISON TABLE
   ========================================================= */

function createPotabilityComparison(prediction) {

    const modelNames = [
        "Logistic Regression",
        "Decision Tree",
        "Random Forest Classifier",
        "SVM",
        "Gradient Boosting Classifier",
        "XGBoost Classifier"
    ];

    let html = `
        <div class="model-comparison-card">
            <h3>💧 Potability Model Comparison</h3>

            <div class="table-wrapper">
                <table class="model-table">
                    <thead>
                        <tr>
                            <th>Model</th>
                            <th>Prediction</th>
                            <th>Status</th>
                        </tr>
                    </thead>
                    <tbody>
    `;

    modelNames.forEach(function (modelName) {

        const key = "Potability - " + modelName;

        const value = prediction[key];

        let status = "Unavailable";

        if (Number(value) === 1) {
            status = "Potable";
        }
        else if (Number(value) === 0) {
            status = "Not Potable";
        }

        html += `
            <tr>
                <td><strong>${escapeHTML(modelName)}</strong></td>
                <td>${value !== undefined && value !== null ? escapeHTML(value) : "N/A"}</td>
                <td>${escapeHTML(status)}</td>
            </tr>
        `;
    });

    html += `
                    </tbody>
                </table>
            </div>
        </div>
    `;

    return html;
}


/* =========================================================
   MANUAL PREDICTION
/* =========================================================
   MANUAL PREDICTION (SINGLE MODEL SELECTION)
   ========================================================= */

const predictionForm =
    document.getElementById("predictionForm");

predictionForm.addEventListener(
    "submit",
    async function (event) {

        event.preventDefault();

        const box =
            document.getElementById("predictionResult");

        const modelSelect =
            document.getElementById("modelSelect");

        const selectedModel =
            modelSelect ? modelSelect.value : "Random Forest Regressor";

        const payload = {
            model: selectedModel
        };

        FEATURES.forEach(function (feature) {

            const input = document.querySelector(
                '[name="' + feature + '"]'
            );

            payload[feature] = Number(input.value);
        });

        box.innerHTML =
            `<div class="notice">🤖 AquaTrace is predicting using <b>${escapeHTML(selectedModel)}</b>...</div>`;

        try {

            const response = await fetch(
                "/api/predict",
                {
                    method: "POST",

                    headers: {
                        "Content-Type": "application/json"
                    },

                    body: JSON.stringify(payload)
                }
            );

            const data = await response.json();

            if (!response.ok) {

                throw new Error(
                    data.error || "Prediction failed."
                );
            }

            const prediction = data.prediction || {};
            const modelUsed = prediction.selected_model || data.selected_model || selectedModel;
            sessionStorage.setItem("selectedModel", modelUsed);
            localStorage.setItem("selectedModel", modelUsed);
            try {
                localStorage.setItem("lastManualPrediction", JSON.stringify(prediction));
            } catch (storageErr) {
                console.warn("Could not save last manual prediction:", storageErr);
            }

            const wqi =
                prediction["Predicted WQI"];

            const wqiStatus =
                prediction["Predicted WQI Status"];

            const calcWqi =
                prediction["Calculated WQI"];

            const calcWqiStatus =
                prediction["Calculated WQI Status"];

            const screening =
                prediction.screening || null;

            const ood =
                prediction.training_range_check || null;

            const reliabilityWarning =
                prediction.reliability_warning || null;

            const conflictWarning =
                prediction.conflict_warning || null;

            const potability =
                prediction["Predicted Potability"];

            const potabilityStatus =
                prediction["Potability Status"];

            const confidence =
                prediction["Potability Confidence"];

            /* Render Single Model Prediction Result */
            let html = `
                <div class="notice success" style="margin-top: 20px;">

                    <h3>✅ Prediction Complete</h3>

                    <p>
                        <b>Selected Model:</b>
                        <span class="badge" style="background:#0077b6; color:#fff; padding:4px 10px; border-radius:4px; font-weight:bold;">
                            ${escapeHTML(modelUsed)}
                        </span>
                    </p>
            `;

            if (wqi !== null && wqi !== undefined) {
                let badgeColor = "#13795b";
                if (wqiStatus === "Good") badgeColor = "#0077b6";
                else if (wqiStatus === "Poor") badgeColor = "#8a6500";
                else if (wqiStatus === "Very Poor" || wqiStatus === "Unsuitable for Drinking") badgeColor = "#b42318";

                html += `
                    <hr style="margin: 12px 0; border: none; border-top: 1px solid rgba(0,0,0,0.08);">
                    <p style="font-size: 16px;">
                        <b>Predicted Water Quality Index (WQI):</b>
                        <span style="font-size: 20px; font-weight: bold; color: ${badgeColor};">
                            ${formatNumber(wqi, 4)}
                        </span>
                    </p>

                    <p>
                        <b>Water Quality Status:</b>
                        <span class="badge" style="background:${badgeColor}; color:#fff; padding:4px 10px; border-radius:4px; font-weight:bold;">
                            ${escapeHTML(wqiStatus || "N/A")}
                        </span>
                    </p>

                    <p class="small" style="color: var(--muted); margin-top: 4px;">
                        WAWQI Scale: 0–25 (Excellent), 26–50 (Good), 51–75 (Poor), 76–100 (Very Poor), &gt;100 (Unsuitable for Drinking)
                    </p>
                `;
            }

            if (calcWqi !== null && calcWqi !== undefined) {
                html += `
                    <p class="small" style="margin-top: 6px;">
                        <b>Calculated WAWQI (Formula Reference):</b> ${formatNumber(calcWqi, 4)} (${escapeHTML(calcWqiStatus || "N/A")})
                    </p>
                `;
            }

            if (potability !== null && potability !== undefined) {
                const isPotable = Number(potability) === 1;
                const potBadgeColor = isPotable ? "#13795b" : "#b42318";
                const potText = isPotable ? "Potable Water (ML Model)" : "Non-Potable Water (ML Model)";

                html += `
                    <hr style="margin: 12px 0; border: none; border-top: 1px solid rgba(0,0,0,0.08);">
                    <p style="font-size: 16px;">
                        <b>ML Potability Output:</b>
                        <span class="badge" style="background:${potBadgeColor}; color:#fff; padding:4px 10px; border-radius:4px; font-weight:bold; font-size: 15px;">
                            ${potText}
                        </span>
                    </p>
                `;

                if (confidence !== null && confidence !== undefined) {
                    html += `
                        <p>
                            <b>Prediction Confidence:</b>
                            <span style="font-weight: bold;">${confidence}%</span>
                        </p>
                    `;
                }
            }

            if (conflictWarning) {
                html += `
                    <div class="notice error" style="margin-top: 14px;">
                        <b>⚠️ ${escapeHTML(conflictWarning)}</b>
                    </div>
                `;
            }

            if (reliabilityWarning) {
                html += `
                    <div class="notice warning" style="margin-top: 12px;">
                        <b>⚠️ ${escapeHTML(reliabilityWarning)}</b>
                    </div>
                `;
            }

            if (screening) {
                const scrColor = screening.screening_passed ? "#13795b" : "#b42318";
                const scrBoxCls = screening.screening_passed ? "success" : "error";
                html += `
                    <div class="notice ${scrBoxCls}" style="margin-top: 14px;">
                        <p style="margin:0 0 6px 0;">
                            <b>Potability Screening Result:</b>
                            <span class="badge" style="background:${scrColor}; color:#fff; padding:4px 10px; border-radius:4px; font-weight:bold;">
                                ${escapeHTML(screening.screening_result)}
                            </span>
                        </p>
                `;
                if (screening.failed_parameters && screening.failed_parameters.length > 0) {
                    html += `
                        <p style="margin:6px 0 4px 0;">
                            <b>Failed Parameters (${screening.failed_parameters.length}):</b>
                            ${escapeHTML(screening.failed_parameters.join(", "))}
                        </p>
                    `;
                }
                if (screening.disclaimer) {
                    html += `<p class="small" style="margin:4px 0 0 0;">${escapeHTML(screening.disclaimer)}</p>`;
                }
                html += `</div>`;

                if (screening.parameter_analysis && screening.parameter_analysis.length > 0) {
                    const oodMap = {};
                    if (ood && ood.ood_parameters) {
                        ood.ood_parameters.forEach(function (item) {
                            oodMap[item.parameter] = item;
                        });
                    }
                    html += `
                        <div class="table-wrap" style="margin-top: 12px;">
                            <table class="model-table">
                                <thead>
                                    <tr>
                                        <th>Parameter</th>
                                        <th>Entered Value</th>
                                        <th>Screening Reference</th>
                                        <th>Status</th>
                                        <th>Training Range</th>
                                    </tr>
                                </thead>
                                <tbody>
                    `;
                    screening.parameter_analysis.forEach(function (row) {
                        let stColor = "#13795b";
                        if (row.status === "Low" || row.status === "High" || row.status === "Missing") stColor = "#b42318";
                        const valText = row.value !== null && row.value !== undefined
                            ? row.value + (row.unit ? " " + row.unit : "")
                            : "N/A";
                        const oodItem = oodMap[row.parameter];
                        const rangeText = oodItem
                            ? `Out of range (${oodItem.train_min}–${oodItem.train_max})`
                            : "In range";
                        const rangeColor = oodItem ? "#8a6500" : "#13795b";
                        html += `
                            <tr>
                                <td><strong>${escapeHTML(row.parameter)}</strong></td>
                                <td>${escapeHTML(valText)}</td>
                                <td>${escapeHTML(row.threshold)}</td>
                                <td style="color:${stColor}; font-weight:bold;">${escapeHTML(row.status)}</td>
                                <td style="color:${rangeColor}; font-weight:bold;">${escapeHTML(rangeText)}</td>
                            </tr>
                        `;
                    });
                    html += `
                                </tbody>
                            </table>
                        </div>
                    `;
                }
            }

            html += `
                <div style="margin-top: 18px;">
                    <a class="btn" href="/results.html?model=${encodeURIComponent(modelUsed)}" style="display:inline-block; text-decoration:none;">
                        📊 View in Results Dashboard
                    </a>
                </div>
            `;

            html += `</div>`;

            box.innerHTML = html;

        }
        catch (error) {

            box.innerHTML = `
                <div class="notice error">

                    <h3>❌ Prediction Failed</h3>

                    <p>
                        ${escapeHTML(error.message)}
                    </p>

                </div>
            `;
        }
    }
);


/* =========================================================
   UPLOAD PERSISTENCE (IndexedDB + localStorage)
   ========================================================= */

const UPLOAD_DB_NAME = "AquaTraceUploadDB";
const UPLOAD_STORE_NAME = "files";
const UPLOAD_RECORD_KEY = "currentUpload";
const UPLOAD_RESULT_KEY = "uploadedFileResultHTML";
const UPLOAD_MODEL_KEY = "selectedUploadModel";

let persistedFile = null;

function openUploadDB() {
    return new Promise(function (resolve, reject) {
        if (!window.indexedDB) {
            reject(new Error("IndexedDB unavailable"));
            return;
        }
        const request = indexedDB.open(UPLOAD_DB_NAME, 1);
        request.onupgradeneeded = function (event) {
            const db = event.target.result;
            if (!db.objectStoreNames.contains(UPLOAD_STORE_NAME)) {
                db.createObjectStore(UPLOAD_STORE_NAME);
            }
        };
        request.onsuccess = function () {
            resolve(request.result);
        };
        request.onerror = function () {
            reject(request.error);
        };
    });
}

async function savePersistedFile(file, modelName) {
    try {
        const buffer = await file.arrayBuffer();
        const db = await openUploadDB();
        await new Promise(function (resolve, reject) {
            const tx = db.transaction(UPLOAD_STORE_NAME, "readwrite");
            tx.objectStore(UPLOAD_STORE_NAME).put({
                name: file.name,
                type: file.type,
                size: file.size,
                lastModified: file.lastModified,
                buffer: buffer,
                model: modelName || ""
            }, UPLOAD_RECORD_KEY);
            tx.oncomplete = resolve;
            tx.onerror = function () { reject(tx.error); };
        });
        db.close();
    } catch (err) {
        console.warn("Could not persist uploaded file:", err);
    }
}

async function loadPersistedFile() {
    try {
        const db = await openUploadDB();
        const record = await new Promise(function (resolve, reject) {
            const tx = db.transaction(UPLOAD_STORE_NAME, "readonly");
            const req = tx.objectStore(UPLOAD_STORE_NAME).get(UPLOAD_RECORD_KEY);
            req.onsuccess = function () { resolve(req.result || null); };
            req.onerror = function () { reject(req.error); };
        });
        db.close();
        return record;
    } catch (err) {
        console.warn("Could not load persisted file:", err);
        return null;
    }
}

async function deletePersistedFile() {
    try {
        const db = await openUploadDB();
        await new Promise(function (resolve, reject) {
            const tx = db.transaction(UPLOAD_STORE_NAME, "readwrite");
            tx.objectStore(UPLOAD_STORE_NAME).delete(UPLOAD_RECORD_KEY);
            tx.oncomplete = resolve;
            tx.onerror = function () { reject(tx.error); };
        });
        db.close();
    } catch (err) {
        console.warn("Could not delete persisted file:", err);
    }
}

function formatFileSize(bytes) {
    if (!Number.isFinite(bytes)) return "";
    if (bytes < 1024) return bytes + " B";
    if (bytes < 1024 * 1024) return (bytes / 1024).toFixed(1) + " KB";
    return (bytes / (1024 * 1024)).toFixed(2) + " MB";
}

function setFileInputFiles(input, file) {
    if (!input || !file) return;
    try {
        const dt = new DataTransfer();
        dt.items.add(file);
        input.files = dt.files;
    } catch (err) {
        console.warn("DataTransfer not supported for restoring file input:", err);
    }
}

function updateUploadedFileInfo(file) {
    const info = document.getElementById("uploadedFileInfo");
    if (!info) return;
    if (file) {
        const sizeLabel = formatFileSize(file.size);
        info.textContent = "Uploaded file: " + file.name + (sizeLabel ? " (" + sizeLabel + ")" : "");
    } else {
        info.textContent = "";
    }
}

function saveUploadResultState(html, modelName) {
    try {
        localStorage.setItem(UPLOAD_RESULT_KEY, html);
        if (modelName) {
            localStorage.setItem(UPLOAD_MODEL_KEY, modelName);
        }
    } catch (err) {
        console.warn("Could not save upload result:", err);
    }
}

const modelSelectEl = document.getElementById("modelSelect");
const uploadModelSelectEl = document.getElementById("uploadModelSelect");
const fileInputEl = document.getElementById("fileInput");
const clearUploadBtn = document.getElementById("clearUploadBtn");

if (modelSelectEl) {
    modelSelectEl.addEventListener("change", function () {
        sessionStorage.setItem("selectedModel", modelSelectEl.value);
        localStorage.setItem("selectedModel", modelSelectEl.value);
        localStorage.setItem(MANUAL_MODEL_KEY, modelSelectEl.value);
    });
}

if (uploadModelSelectEl) {
    uploadModelSelectEl.addEventListener("change", function () {
        sessionStorage.setItem("selectedModel", uploadModelSelectEl.value);
        localStorage.setItem("selectedModel", uploadModelSelectEl.value);
        localStorage.setItem(UPLOAD_MODEL_KEY, uploadModelSelectEl.value);
    });
}

if (fileInputEl) {
    fileInputEl.addEventListener("change", function () {
        if (fileInputEl.files && fileInputEl.files.length > 0) {
            persistedFile = fileInputEl.files[0];
            updateUploadedFileInfo(persistedFile);
            const modelName = uploadModelSelectEl ? uploadModelSelectEl.value : "";
            savePersistedFile(persistedFile, modelName);
        } else if (persistedFile) {
            // Keep existing file if user canceled the file picker
            setFileInputFiles(fileInputEl, persistedFile);
            updateUploadedFileInfo(persistedFile);
        }
    });
}

if (clearUploadBtn) {
    clearUploadBtn.addEventListener("click", async function () {
        persistedFile = null;
        if (fileInputEl) {
            fileInputEl.value = "";
        }
        updateUploadedFileInfo(null);
        const box = document.getElementById("uploadResult");
        if (box) {
            box.innerHTML = "";
        }
        localStorage.removeItem(UPLOAD_RESULT_KEY);
        localStorage.removeItem(UPLOAD_MODEL_KEY);
        await deletePersistedFile();
    });
}

async function restorePersistedUpload() {
    const box = document.getElementById("uploadResult");
    const savedUploadModel = localStorage.getItem(UPLOAD_MODEL_KEY);
    if (savedUploadModel && uploadModelSelectEl) {
        uploadModelSelectEl.value = savedUploadModel;
    }

    const record = await loadPersistedFile();
    if (record && record.buffer && record.name) {
        persistedFile = new File([record.buffer], record.name, {
            type: record.type || "",
            lastModified: record.lastModified || Date.now()
        });
        setFileInputFiles(fileInputEl, persistedFile);
        updateUploadedFileInfo(persistedFile);
        if (record.model && uploadModelSelectEl && !savedUploadModel) {
            uploadModelSelectEl.value = record.model;
        }
    }

    const savedResult = localStorage.getItem(UPLOAD_RESULT_KEY);
    if (savedResult && box && persistedFile) {
        box.innerHTML = savedResult;
    }
}

restorePersistedUpload();


/* =========================================================
   DATASET UPLOAD
   ========================================================= */

const uploadButton =
    document.getElementById("uploadBtn");

uploadButton.addEventListener(
    "click",
    async function () {

        const input =
            document.getElementById("fileInput");

        const box =
            document.getElementById("uploadResult");

        const file =
            (input.files && input.files.length > 0)
                ? input.files[0]
                : persistedFile;

        if (!file) {

            box.innerHTML =
                `
                <div class="notice error">
                    Please select a CSV or Excel file first.
                </div>
                `;

            return;
        }

        persistedFile = file;
        updateUploadedFileInfo(persistedFile);

        const uploadModelSelect =
            document.getElementById("uploadModelSelect");

        const selectedUploadModel =
            uploadModelSelect ? uploadModelSelect.value : "Random Forest Regressor";

        await savePersistedFile(file, selectedUploadModel);

        const formData =
            new FormData();

        formData.append(
            "file",
            file
        );

        formData.append(
            "model",
            selectedUploadModel
        );


        box.innerHTML =
            `
            <div class="notice">
                🔍 AquaTrace is predicting dataset using <b>${escapeHTML(selectedUploadModel)}</b>...
            </div>
            `;


        try {

            const response =
                await fetch(
                    "/api/upload-predict",
                    {
                        method: "POST",
                        body: formData
                    }
                );


            const data =
                await response.json();


            if (!response.ok) {

                throw new Error(
                    data.error || "Upload failed."
                );
            }


            /* =================================================
               PARTIAL DATASET
               ================================================= */

            if (data.prediction_ready === false) {

                let html = `
                    <div class="notice">

                        <h3>✅ Dataset Accepted</h3>

                        <p>
                            AquaTrace recognized this as a
                            water-quality dataset.
                        </p>

                        <p>
                            <b>Rows detected:</b>
                            ${data.rows || 0}
                        </p>
                `;


                if (
                    data.missing_features &&
                    data.missing_features.length > 0
                ) {

                    html += `
                        <h4>⚠️ Missing Parameters</h4>

                        <ul>
                    `;

                    data.missing_features.forEach(
                        function (feature) {

                            html += `
                                <li>
                                    ${escapeHTML(feature)}
                                </li>
                            `;
                        }
                    );

                    html += `
                        </ul>

                        <p>
                            Missing parameters can be estimated
                            using AquaTrace's preprocessing pipeline.
                        </p>
                    `;
                }


                if (
                    data.numeric_failures &&
                    data.numeric_failures.length > 0
                ) {

                    html += `
                        <h4>⚠️ Columns Without Usable Numeric Values</h4>

                        <ul>
                    `;

                    data.numeric_failures.forEach(
                        function (feature) {

                            html += `
                                <li>
                                    ${escapeHTML(feature)}
                                </li>
                            `;
                        }
                    );

                    html += `
                        </ul>
                    `;
                }


                html += `
                        <p>
                            <b>
                                The dataset is accepted, but the
                                server did not return prediction
                                results for this upload.
                            </b>
                        </p>

                    </div>
                `;


                box.innerHTML = html;
                saveUploadResultState(html, selectedUploadModel);

                return;
            }


            /* =================================================
               COMPLETE DATASET / SUCCESSFUL PREDICTION
               ================================================= */

            if (data.prediction_ready === true) {

                const modelUsed = data.selected_model || selectedUploadModel;
                sessionStorage.setItem("selectedModel", modelUsed);
                localStorage.setItem("selectedModel", modelUsed);
                localStorage.removeItem("lastManualPrediction");

                let html = `
                    <div class="notice success">

                        <h3>🎉 Prediction Successful</h3>

                        <p>
                            <b>${data.rows}</b>
                            rows predicted successfully.
                        </p>

                        <p>
                            AquaTrace generated predictions using
                            <b>${escapeHTML(modelUsed)}</b>.
                        </p>

                        <p>
                            <a
                                class="btn"
                                href="/results.html?model=${encodeURIComponent(modelUsed)}"
                            >
                                📊 View Results
                            </a>
                        </p>
                `;


                if (data.download_csv) {

                    html += `
                        <p>
                            <a href="${data.download_csv}?model=${encodeURIComponent(modelUsed)}">
                                ⬇️ Download CSV (${escapeHTML(modelUsed)})
                            </a>
                        </p>
                    `;
                }


                if (data.download_xlsx) {

                    html += `
                        <p>
                            <a href="${data.download_xlsx}?model=${encodeURIComponent(modelUsed)}">
                                ⬇️ Download Excel (${escapeHTML(modelUsed)})
                            </a>
                        </p>
                    `;
                }


                html += `
                    </div>
                `;


                box.innerHTML = html;
                saveUploadResultState(html, modelUsed);

                return;
            }


            /* =================================================
               UNEXPECTED RESPONSE
               ================================================= */

            box.innerHTML =
                `
                <div class="notice error">

                    <h3>⚠️ Unexpected Server Response</h3>

                    <p>
                        AquaTrace received an unexpected response
                        from the prediction server.
                    </p>

                </div>
                `;
            saveUploadResultState(box.innerHTML, selectedUploadModel);

        }
        catch (error) {

            box.innerHTML =
                `
                <div class="notice error">

                    <h3>❌ Upload Failed</h3>

                    <p>
                        ${escapeHTML(error.message)}
                    </p>

                </div>
                `;
            saveUploadResultState(box.innerHTML, selectedUploadModel);
        }
    }
);