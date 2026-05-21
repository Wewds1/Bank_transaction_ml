/*
 * dashboard.js
 * State management, Ajax bindings, Chart.js integrations, and dynamic UI animations for Aetheris.
 */

// Global State
let currentTab = 'dashboard';
let charts = {};
let currentQueuePage = 0;
const queuePageSize = 8;
let selectedQueueRowId = null;

// Clock update loop
function startClock() {
    const clockEl = document.getElementById('live-clock');
    if (clockEl) {
        setInterval(() => {
            const now = new Date();
            const year = now.getFullYear();
            const month = String(now.getMonth() + 1).padStart(2, '0');
            const day = String(now.getDate()).padStart(2, '0');
            const hours = String(now.getHours()).padStart(2, '0');
            const minutes = String(now.getMinutes()).padStart(2, '0');
            const seconds = String(now.getSeconds()).padStart(2, '0');
            clockEl.textContent = `${year}-${month}-${day} ${hours}:${minutes}:${seconds}`;
        }, 1000);
    }
}

// Tab switcher
function switchTab(tabId) {
    // Deactivate previous active elements
    document.querySelectorAll('.nav-item').forEach(el => el.classList.remove('active'));
    document.querySelectorAll('.tab-content').forEach(el => el.classList.remove('active'));
    
    // Activate new elements
    const activeBtn = document.getElementById(`btn-tab-${tabId}`);
    const activeContent = document.getElementById(`tab-${tabId}`);
    
    if (activeBtn) activeBtn.classList.add('active');
    if (activeContent) activeContent.classList.add('active');
    
    currentTab = tabId;
    
    // Load respective tab data
    if (tabId === 'dashboard') {
        fetchStats();
    } else if (tabId === 'queue') {
        updateQueue(0);
    } else if (tabId === 'models') {
        fetchModels();
    }
}

// ----------------------------------------------------
// EXECUTIVE SUMMARY: STATS & CHARTS
// ----------------------------------------------------
async function fetchStats() {
    try {
        const response = await fetch('/api/stats');
        if (!response.ok) throw new Error('Failed to load stats');
        const stats = await response.json();
        
        // Update widgets
        document.getElementById('stat-total-txns').textContent = stats.total_transactions.toLocaleString();
        document.getElementById('stat-high-risk').textContent = stats.high_risk_count.toLocaleString();
        document.getElementById('stat-avg-risk').textContent = stats.average_risk_score.toFixed(2);
        document.getElementById('stat-anom-rate').textContent = `${(stats.anomaly_rate * 100).toFixed(2)}%`;
        
        // Update sidebar badge
        const queueBadge = document.getElementById('nav-queue-count');
        if (queueBadge) {
            queueBadge.textContent = stats.high_risk_count;
            queueBadge.style.display = stats.high_risk_count > 0 ? 'inline-block' : 'none';
        }
        
        // Render Charts
        renderCountryRiskChart(stats.country_risk_means, stats.country_high_risk_counts);
        renderTypeRiskChart(stats.txn_type_risk_means);
        renderClusterSizeChart(stats.cluster_distribution);
        
    } catch (err) {
        console.error("Error loading stats: ", err);
    }
}

function renderCountryRiskChart(riskMeans, highRiskCounts) {
    const ctx = document.getElementById('chart-country-risk').getContext('2d');
    if (charts['country-risk']) charts['country-risk'].destroy();
    
    const countries = Object.keys(riskMeans);
    const means = Object.values(riskMeans);
    const counts = countries.map(c => highRiskCounts[c] || 0);
    
    charts['country-risk'] = new Chart(ctx, {
        type: 'bar',
        data: {
            labels: countries,
            datasets: [
                {
                    label: 'Average Risk Score (0-10)',
                    data: means,
                    backgroundColor: 'rgba(147, 51, 234, 0.45)',
                    borderColor: 'rgba(147, 51, 234, 0.85)',
                    borderWidth: 1.5,
                    borderRadius: 6,
                    yAxisID: 'y'
                },
                {
                    label: 'High-Risk Incidents (Count)',
                    data: counts,
                    backgroundColor: 'rgba(236, 72, 153, 0.45)',
                    borderColor: 'rgba(236, 72, 153, 0.85)',
                    borderWidth: 1.5,
                    borderRadius: 6,
                    yAxisID: 'y1'
                }
            ]
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            plugins: {
                legend: {
                    labels: { color: 'rgba(255, 255, 255, 0.7)', font: { family: 'Inter' } }
                }
            },
            scales: {
                x: {
                    grid: { color: 'rgba(255, 255, 255, 0.04)' },
                    ticks: { color: 'rgba(255, 255, 255, 0.6)' }
                },
                y: {
                    position: 'left',
                    grid: { color: 'rgba(255, 255, 255, 0.04)' },
                    ticks: { color: 'rgba(255, 255, 255, 0.6)' },
                    min: 0,
                    max: 10
                },
                y1: {
                    position: 'right',
                    grid: { drawOnChartArea: false },
                    ticks: { color: 'rgba(255, 255, 255, 0.6)' }
                }
            }
        }
    });
}

function renderTypeRiskChart(typeMeans) {
    const ctx = document.getElementById('chart-type-risk').getContext('2d');
    if (charts['type-risk']) charts['type-risk'].destroy();
    
    const types = Object.keys(typeMeans);
    const means = Object.values(typeMeans);
    
    charts['type-risk'] = new Chart(ctx, {
        type: 'radar',
        data: {
            labels: types,
            datasets: [{
                label: 'Average Risk Level',
                data: means,
                backgroundColor: 'rgba(6, 180, 217, 0.15)',
                borderColor: 'rgba(6, 180, 217, 0.8)',
                pointBackgroundColor: 'rgba(6, 180, 217, 1)',
                borderWidth: 2
            }]
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            plugins: {
                legend: { display: false }
            },
            scales: {
                r: {
                    angleLines: { color: 'rgba(255, 255, 255, 0.05)' },
                    grid: { color: 'rgba(255, 255, 255, 0.05)' },
                    pointLabels: { color: 'rgba(255, 255, 255, 0.6)', font: { family: 'Outfit', size: 10 } },
                    ticks: { color: 'rgba(255, 255, 255, 0.4)', backdropColor: 'transparent' },
                    min: 0
                }
            }
        }
    });
}

function renderClusterSizeChart(clusterDist) {
    const ctx = document.getElementById('chart-cluster-size').getContext('2d');
    if (charts['cluster-size']) charts['cluster-size'].destroy();
    
    // Sort clusters logically
    const clusters = Object.keys(clusterDist).sort();
    const sizes = clusters.map(c => clusterDist[c]);
    const labels = clusters.map(c => `Cluster ${c}`);
    
    const colors = [
        'rgba(147, 51, 234, 0.55)', // Purple
        'rgba(6, 180, 217, 0.55)',  // Cyan
        'rgba(16, 185, 129, 0.55)', // Green
        'rgba(249, 115, 22, 0.55)', // Orange
        'rgba(236, 72, 153, 0.55)', // Pink
        'rgba(100, 116, 139, 0.55)' // Slate
    ];
    
    charts['cluster-size'] = new Chart(ctx, {
        type: 'doughnut',
        data: {
            labels: labels,
            datasets: [{
                data: sizes,
                backgroundColor: colors.slice(0, clusters.length),
                borderColor: 'rgba(6, 8, 19, 0.6)',
                borderWidth: 2
            }]
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            plugins: {
                legend: {
                    position: 'right',
                    labels: { color: 'rgba(255, 255, 255, 0.7)', font: { family: 'Inter', size: 11 } }
                }
            }
        }
    });
}

// ----------------------------------------------------
// SURVEILLANCE QUEUE LEDGER & DETAIL PANEL
// ----------------------------------------------------
function updateRiskSlider(val) {
    document.getElementById('risk-slider-val').textContent = val;
    updateQueue(0);
}

async function updateQueue(page = 0) {
    currentQueuePage = page;
    const search = document.getElementById('search-input').value;
    const acctType = document.getElementById('account-type-filter').value;
    const minRisk = document.getElementById('risk-slider').value;
    
    const offset = page * queuePageSize;
    
    try {
        const queryParams = new URLSearchParams({
            limit: queuePageSize,
            offset: offset,
            min_risk: minRisk,
            acct_type: acctType
        });
        
        if (search) queryParams.append('search', search);
        
        const response = await fetch(`/api/flagged?${queryParams.toString()}`);
        if (!response.ok) throw new Error("Failed to fetch queue");
        
        const res = await response.json();
        renderQueueTable(res.data);
        renderPagination(res.total, page);
        
    } catch (err) {
        console.error("Queue loader error: ", err);
    }
}

function renderQueueTable(data) {
    const tbody = document.getElementById('queue-table-body');
    tbody.innerHTML = '';
    
    if (data.length === 0) {
        tbody.innerHTML = `<tr><td colspan="7" style="text-align: center; color: var(--text-muted); padding: 40px;">No high-risk records match the filter baseline.</td></tr>`;
        return;
    }
    
    data.forEach(row => {
        const tr = document.createElement('tr');
        tr.id = `queue-row-${row.transaction_id}`;
        if (selectedQueueRowId === row.transaction_id) {
            tr.classList.add('selected');
        }
        
        // Color-coded risk badge
        let riskClass = 'low';
        if (row.risk_score >= 6) riskClass = 'high';
        else if (row.risk_score >= 3) riskClass = 'medium';
        
        tr.innerHTML = `
            <td class="txn-id-cell">${row.transaction_id}</td>
            <td>${row.customer_segment}</td>
            <td>${row.txn_type}</td>
            <td class="amount-cell">$${row.txn_amount.toLocaleString(undefined, {minimumFractionDigits: 2, maximumFractionDigits: 2})}</td>
            <td><span style="font-family: 'JetBrains Mono', monospace; font-weight: 700; color: var(--accent-purple)">${row.counterparty_country}</span></td>
            <td><span class="risk-badge ${riskClass}">${row.risk_score}</span></td>
            <td><button class="view-details-btn" onclick="selectQueueRow('${row.transaction_id}')">Investigate</button></td>
        `;
        
        // Bind double click
        tr.addEventListener('dblclick', () => {
            selectQueueRow(row.transaction_id);
        });
        
        tbody.appendChild(tr);
    });
}

function renderPagination(total, currentPage) {
    const container = document.getElementById('pagination-controls');
    container.innerHTML = '';
    
    const maxPage = Math.ceil(total / queuePageSize) - 1;
    const startIdx = total === 0 ? 0 : currentPage * queuePageSize + 1;
    const endIdx = Math.min((currentPage + 1) * queuePageSize, total);
    
    container.innerHTML = `
        <div class="pagination-info">Showing <strong>${startIdx}-${endIdx}</strong> of <strong>${total}</strong> alerts</div>
        <div class="pagination-buttons">
            <button class="pagination-btn" id="pagination-prev" ${currentPage === 0 ? 'disabled' : ''} onclick="updateQueue(${currentPage - 1})">
                &lt;
            </button>
            <button class="pagination-btn" id="pagination-next" ${currentPage >= maxPage ? 'disabled' : ''} onclick="updateQueue(${currentPage + 1})">
                &gt;
            </button>
        </div>
    `;
}

async function selectQueueRow(txnId) {
    selectedQueueRowId = txnId;
    
    // Highlight table row
    document.querySelectorAll('#queue-table-body tr').forEach(el => el.classList.remove('selected'));
    const selectedRow = document.getElementById(`queue-row-${txnId}`);
    if (selectedRow) selectedRow.classList.add('selected');
    
    // Hide empty state, show content
    document.getElementById('empty-panel-state').classList.add('hidden');
    const detailContent = document.getElementById('panel-details-content');
    detailContent.classList.remove('hidden');
    detailContent.innerHTML = `<div style="text-align: center; padding: 40px; color: var(--text-muted);">LOADING TRANSACTION CONTEXT...</div>`;
    
    try {
        const response = await fetch(`/api/flagged?search=${txnId}`);
        if (!response.ok) throw new Error();
        const res = await response.json();
        
        if (res.data && res.data.length > 0) {
            const data = res.data[0];
            renderDeepDive(data);
        }
    } catch (err) {
        detailContent.innerHTML = `<div style="text-align: center; padding: 40px; color: var(--accent-pink);">FAILED TO LOAD FINGERPRINT AUDIT.</div>`;
    }
}

function renderDeepDive(row) {
    const detailContent = document.getElementById('panel-details-content');
    
    let riskColor = 'var(--accent-green)';
    let riskText = 'LOW LAUNDERING RISK';
    let riskClass = 'low';
    if (row.risk_score >= 6) {
        riskColor = 'var(--accent-pink)';
        riskText = 'EXTREME SURVEILLANCE ALARM';
        riskClass = 'high';
    } else if (row.risk_score >= 3) {
        riskColor = 'var(--accent-orange)';
        riskText = 'MEDIUM ALARM ELEVATED';
        riskClass = 'medium';
    }
    
    // Compile active factor triggers
    let triggerHTML = '';
    let countTriggers = 0;
    
    if (row.cluster_dbscan === -1) {
        countTriggers++;
        triggerHTML += renderTriggerItem("DBSCAN Cluster Density Outlier", "HIGH", 3, "Transaction represents an isolated outlier far from clustered density groups.");
    }
    if (row.iso_forest_anomaly === -1) {
        countTriggers++;
        triggerHTML += renderTriggerItem("Isolation Forest Anomaly Flag", "HIGH", 2, `Isolates quickly under forest partitions (score: ${row.iso_forest_score.toFixed(3)}).`);
    }
    if (row.structuring_flag === 1) {
        countTriggers++;
        triggerHTML += renderTriggerItem("CTR Reporting Structuring Flag", "MEDIUM", 1, `Execution amount ($${row.txn_amount.toLocaleString()}) rests immediately below CTR $10,000 threshold.`);
    }
    if (row.is_high_risk_country === 1) {
        countTriggers++;
        triggerHTML += renderTriggerItem("High-Risk Offshore Country Transfer", "MEDIUM", 1, `Transferred directly to a high-risk surveillance nation (${row.counterparty_country}).`);
    }
    if (row.prior_sar_count > 0) {
        countTriggers += row.prior_sar_count;
        triggerHTML += renderTriggerItem("Active Historical SARs Filed", "HIGH", row.prior_sar_count, `There are ${row.prior_sar_count} prior Suspicious Activity Reports filed on this account.`);
    }
    if (row.kyc_risk_score >= 4.0) {
        countTriggers++;
        triggerHTML += renderTriggerItem("High KYC Risk Score Grade", "LOW", 1, `Customer holds an elevated KYC risk grade rating of ${row.kyc_risk_score}.`);
    }
    
    // Baselines velocity ratio
    const expected7d = Math.max(0.1, row.txn_count_30d / 4);
    const velRatio = row.txn_count_7d / expected7d;
    if (velRatio > 3.0) {
        countTriggers++;
        triggerHTML += renderTriggerItem("Velocity Acceleration Spike", "MEDIUM", 1, `7-day transaction frequency is ${velRatio.toFixed(1)}x higher than monthly weekly averages.`);
    }
    
    const amtvsavg = row.txn_amount / Math.max(1, row.avg_txn_amount_30d);
    if (amtvsavg > 5.0) {
        countTriggers++;
        triggerHTML += renderTriggerItem("Single Spend Vs Average Divergence", "HIGH", 1, `Transaction amount represents a ${amtvsavg.toFixed(1)}x departure from 30d typical spending.`);
    }
    
    if (countTriggers === 0) {
        triggerHTML = `<div style="color: var(--text-muted); font-size: 12px; text-align: center; padding: 15px; border: 1px dashed rgba(255,255,255,0.06); border-radius: 8px;">No explicit heuristic factors triggered. Anomalous metrics are purely structural.</div>`;
    }
    
    // Get cluster profile description
    let clusterProfDesc = `Assigned to K-Means Cluster ${row.cluster_kmeans}. The model groups this transaction based on features including log-transformed financial volumes, cross-border ratio (${(row.cross_border_ratio_30d * 100).toFixed(1)}%), and historical spending bounds.`;
    
    detailContent.innerHTML = `
        <div class="panel-header">
            <div class="panel-title-wrapper">
                <h2 class="panel-title">Audit: ${row.transaction_id}</h2>
                <button class="view-details-btn" onclick="document.getElementById('empty-panel-state').classList.remove('hidden'); document.getElementById('panel-details-content').classList.add('hidden'); selectedQueueRowId=null; document.querySelectorAll('#queue-table-body tr').forEach(el=>el.classList.remove('selected'));">Close</button>
            </div>
            <div class="panel-meta-row">
                <span class="panel-meta-item">Type: <strong>${row.txn_type}</strong></span>
                <span class="panel-meta-item">Seg: <strong>${row.customer_segment}</strong></span>
                <span class="panel-meta-item">Amount: <strong style="color:var(--accent-cyan)">$${row.txn_amount.toLocaleString(undefined, {minimumFractionDigits: 2})}</strong></span>
            </div>
        </div>
        
        <div class="panel-section-title">Integrated Risk Exposure</div>
        <div class="score-visualization-section">
            <div class="radial-risk-indicator" style="color: ${riskColor}">
                <div class="risk-percentage-text">${row.risk_score}</div>
                <div class="risk-level-desc" style="color: ${riskColor}">${riskClass}</div>
            </div>
            <div class="score-details-list">
                <div class="score-headline" style="color: ${riskColor}">${riskText}</div>
                <div class="score-explanation">Combined AML heuristic risk index scored ${row.risk_score}/10 based on multivariate anomalies and flag violations.</div>
            </div>
        </div>
        
        <div class="panel-section-title">ML Centroid Profile Match</div>
        <div class="fingerprint-card">
            <div class="fingerprint-header">
                <div class="fingerprint-cluster-name">Assigned Cluster #${row.cluster_kmeans}</div>
                <div class="fingerprint-match-pct">PCA Distance: ${(row.risk_score > 3 ? "Elevated Outlier" : "Core Cluster")}</div>
            </div>
            <div class="fingerprint-desc">${clusterProfDesc}</div>
        </div>
        
        <div class="panel-section-title">Active Risk Factor Audits</div>
        <div class="triggers-list">
            ${triggerHTML}
        </div>
    `;
}

function renderTriggerItem(name, severity, points, desc) {
    return `
        <div class="trigger-item">
            <div class="trigger-severity-bullet ${severity.toLowerCase()}"></div>
            <div class="trigger-info">
                <div class="trigger-header-row">
                    <div class="trigger-name">${name}</div>
                    <div class="trigger-points">+${points} points</div>
                </div>
                <div class="trigger-desc">${desc}</div>
            </div>
        </div>
    `;
}

// ----------------------------------------------------
// AI SANDBOX SIMULATOR
// ----------------------------------------------------
const presets = {
    normal: {
        amount: 250.00,
        txn_type: 'POS Purchase',
        direction: 'Debit',
        country: 'US',
        high_risk_country: 0,
        structuring: 0,
        balance: 4500.00,
        acct_age: 48,
        acct_type: 'Checking',
        segment: 'Retail',
        sar_count: 0,
        kyc: 1.5,
        count_7d: 3,
        count_30d: 14,
        avg_amount: 320.00,
        max_amount: 850.00,
        counterparties: 5,
        cross_border_ratio: 0.00
    },
    pattern_a: {
        amount: 9800.00,
        txn_type: 'Wire Transfer',
        direction: 'Debit',
        country: 'KY',
        high_risk_country: 1,
        structuring: 1,
        balance: 145000.00,
        acct_age: 14,
        acct_type: 'Business',
        segment: 'SME',
        sar_count: 1,
        kyc: 4.5,
        count_7d: 4,
        count_30d: 12,
        avg_amount: 8500.00,
        max_amount: 9900.00,
        counterparties: 3,
        cross_border_ratio: 0.85
    },
    pattern_b: {
        amount: 15.00,
        txn_type: 'POS Purchase',
        direction: 'Debit',
        country: 'US',
        high_risk_country: 0,
        structuring: 0,
        balance: 2100.00,
        acct_age: 36,
        acct_type: 'Checking',
        segment: 'Retail',
        sar_count: 0,
        kyc: 2.0,
        count_7d: 42,
        count_30d: 55,
        avg_amount: 32.00,
        max_amount: 110.00,
        counterparties: 46,
        cross_border_ratio: 0.05
    },
    pattern_c: {
        amount: 72000.00,
        txn_type: 'Wire Transfer',
        direction: 'Debit',
        country: 'RU',
        high_risk_country: 1,
        structuring: 0,
        balance: 8500.00,
        acct_age: 3,
        acct_type: 'Savings',
        segment: 'Student',
        sar_count: 0,
        kyc: 3.5,
        count_7d: 1,
        count_30d: 3,
        avg_amount: 250.00,
        max_amount: 800.00,
        counterparties: 2,
        cross_border_ratio: 0.95
    }
};

function toggleHighRiskFlag(country) {
    const isHighRisk = ["NG", "RU", "KY", "AE"].includes(country);
    document.getElementById('sb-high-risk-country').value = isHighRisk ? "1" : "0";
}

function loadPreset(key) {
    const p = presets[key];
    if (!p) return;
    
    // Deactivate active preset button class
    document.querySelectorAll('.preset-btn').forEach(btn => btn.classList.remove('active'));
    // Find button to highlight
    event.target.classList.add('active');
    
    // Load Form Values
    document.getElementById('sb-amount').value = p.amount.toFixed(2);
    document.getElementById('sb-txn-type').value = p.txn_type;
    document.getElementById('sb-direction').value = p.direction;
    document.getElementById('sb-country').value = p.country;
    toggleHighRiskFlag(p.country);
    document.getElementById('sb-structuring-flag').value = p.structuring;
    document.getElementById('sb-balance').value = p.balance.toFixed(2);
    document.getElementById('sb-acct-age').value = p.acct_age;
    document.getElementById('sb-acct-type').value = p.acct_type;
    document.getElementById('sb-segment').value = p.segment;
    document.getElementById('sb-sar-count').value = p.sar_count;
    document.getElementById('sb-kyc').value = p.kyc.toFixed(1);
    document.getElementById('sb-count-7d').value = p.count_7d;
    document.getElementById('sb-count-30d').value = p.count_30d;
    document.getElementById('sb-avg-amount').value = p.avg_amount.toFixed(2);
    document.getElementById('sb-max-amount').value = p.max_amount.toFixed(2);
    document.getElementById('sb-counterparties').value = p.counterparties;
    document.getElementById('sb-cross-border-ratio').value = p.cross_border_ratio.toFixed(2);
}

async function submitSandbox(e) {
    e.preventDefault();
    
    // Hide initial / results panel and show loader animation
    document.getElementById('sandbox-initial-state').classList.add('hidden');
    document.getElementById('sandbox-results-panel').classList.add('hidden');
    const scanPane = document.getElementById('scan-animation-screen');
    scanPane.classList.remove('hidden');
    
    const consoleEl = document.getElementById('scan-console-text');
    
    // Animated loading timeline
    const stages = [
        { text: "ISOLATING TRANSACTION VECTORS...", delay: 0 },
        { text: "PROJECTING MULTI-DIMENSIONAL PCA SPACE...", delay: 350 },
        { text: "CALCULATING CENTROID EUCLIDEAN DISTANCE...", delay: 700 },
        { text: "EVALUATING INTEGRATED RISK MATRIX...", delay: 1050 },
        { text: "COMPILING DIAGNOSTIC AUDIT TRAIL...", delay: 1350 }
    ];
    
    stages.forEach(stage => {
        setTimeout(() => {
            consoleEl.textContent = stage.text;
        }, stage.delay);
    });
    
    // Fetch values from Form
    const country = document.getElementById('sb-country').value;
    const isHighRisk = ["NG", "RU", "KY", "AE"].includes(country) ? 1 : 0;
    
    const payload = {
        account_type: document.getElementById('sb-acct-type').value,
        account_age_months: parseInt(document.getElementById('sb-acct-age').value),
        account_balance: parseFloat(document.getElementById('sb-balance').value),
        customer_age: parseInt(document.getElementById('sb-customer-age').value),
        customer_segment: document.getElementById('sb-segment').value,
        txn_type: document.getElementById('sb-txn-type').value,
        txn_direction: document.getElementById('sb-direction').value,
        txn_amount: parseFloat(document.getElementById('sb-amount').value),
        counterparty_country: country,
        is_high_risk_country: isHighRisk,
        is_cross_border: (country !== "US") ? 1 : 0,
        txn_count_7d: parseInt(document.getElementById('sb-count-7d').value),
        txn_count_30d: parseInt(document.getElementById('sb-count-30d').value),
        avg_txn_amount_30d: parseFloat(document.getElementById('sb-avg-amount').value),
        max_txn_amount_30d: parseFloat(document.getElementById('sb-max-amount').value),
        unique_counterparties_30d: parseInt(document.getElementById('sb-counterparties').value),
        cross_border_ratio_30d: parseFloat(document.getElementById('sb-cross-border-ratio').value),
        structuring_flag: parseInt(document.getElementById('sb-structuring-flag').value),
        prior_sar_count: parseInt(document.getElementById('sb-sar-count').value),
        kyc_risk_score: parseFloat(document.getElementById('sb-kyc').value),
        hour_of_day: parseInt(document.getElementById('sb-hour').value),
        day_of_week: parseInt(document.getElementById('sb-day').value),
        is_weekend: parseInt(document.getElementById('sb-weekend').value),
        month: parseInt(document.getElementById('sb-month').value)
    };
    
    const apiCallStart = Date.now();
    
    try {
        const response = await fetch('/api/predict', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(payload)
        });
        
        if (!response.ok) throw new Error("API Exception");
        const res = await response.json();
        
        // Ensure animation runs at least 1.6s for UX immersion
        const elapsed = Date.now() - apiCallStart;
        const remainingDelay = Math.max(0, 1600 - elapsed);
        
        setTimeout(() => {
            scanPane.classList.add('hidden');
            const resultsPane = document.getElementById('sandbox-results-panel');
            resultsPane.classList.remove('hidden');
            renderSandboxResults(res, payload);
        }, remainingDelay);
        
    } catch (err) {
        setTimeout(() => {
            scanPane.classList.add('hidden');
            const initialPane = document.getElementById('sandbox-initial-state');
            initialPane.classList.remove('hidden');
            alert("Model Sandbox Scan Failed. Ensure app.py is online.");
        }, 1000);
    }
}

function renderSandboxResults(res, payload) {
    const resultsPane = document.getElementById('sandbox-results-panel');
    
    let riskColor = 'var(--accent-green)';
    let riskText = 'NORMAL TRANSACTION';
    let riskClass = 'low';
    if (res.risk_score >= 6) {
        riskColor = 'var(--accent-pink)';
        riskText = 'SURVEILLANCE RADAR WARNING';
        riskClass = 'high';
    } else if (res.risk_score >= 3) {
        riskColor = 'var(--accent-orange)';
        riskText = 'ELEVATED ANOMALY SUSPICION';
        riskClass = 'medium';
    }
    
    let triggersHTML = '';
    res.triggers.forEach(t => {
        triggersHTML += renderTriggerItem(t.factor, t.severity, t.score, t.description);
    });
    
    if (res.triggers.length === 0) {
        triggersHTML = `<div style="color: var(--text-muted); font-size: 12.5px; text-align: center; padding: 20px; border: 1px dashed rgba(255,255,255,0.06); border-radius: 8px;">Transaction fits normal distribution profiles perfectly. No ML deviations.</div>`;
    }
    
    resultsPane.innerHTML = `
        <div class="panel-header" style="margin-top:0;">
            <div class="panel-title-wrapper">
                <h2 class="panel-title">AI Scanner Diagnosis</h2>
                <span class="risk-badge ${riskClass}">Risk ${res.risk_score}</span>
            </div>
            <div class="panel-meta-row">
                <span>Amount: <strong>$${payload.txn_amount.toLocaleString(undefined, {minimumFractionDigits: 2})}</strong></span>
                <span>Type: <strong>${payload.txn_type}</strong></span>
                <span>Centroid Dist: <strong>${res.distance_to_centroid.toFixed(2)}</strong></span>
            </div>
        </div>
        
        <div class="panel-section-title" style="margin-top:0;">AML Assessment Score</div>
        <div class="score-visualization-section" style="margin-bottom:20px;">
            <div class="radial-risk-indicator" style="color: ${riskColor}">
                <div class="risk-percentage-text">${res.risk_score}</div>
                <div class="risk-level-desc" style="color: ${riskColor}">${riskClass}</div>
            </div>
            <div class="score-details-list">
                <div class="score-headline" style="color: ${riskColor}">${riskText}</div>
                <div class="score-explanation">Centroid distance matches K-Means Cluster #${res.kmeans_cluster}. Risk triggers returned ${res.triggers.length} warning anomalies.</div>
            </div>
        </div>
        
        <div class="panel-section-title">ML Cluster Alignment Profile</div>
        <div class="fingerprint-card">
            <div class="fingerprint-header">
                <div class="fingerprint-cluster-name">${res.cluster_label}</div>
                <div class="fingerprint-match-pct">K-Means Cluster #${res.kmeans_cluster}</div>
            </div>
            <div class="fingerprint-desc">PCA coordinates map near cluster #${res.kmeans_cluster} center. Isolation Forest anomaly rating indicates ${res.isolation_forest_anomaly === -1 ? 'elevated partition velocity (flagged)' : 'normal density parameters'}.</div>
        </div>
        
        <div class="panel-section-title">Active AI Risk Factor Audits</div>
        <div class="triggers-list">
            ${triggersHTML}
        </div>
    `;
}

// ----------------------------------------------------
// MODEL PERFORMANCE & DIAGNOSTICS HUB
// ----------------------------------------------------
async function fetchModels() {
    try {
        const response = await fetch('/api/models');
        if (!response.ok) throw new Error("Failed to load metrics");
        const data = await response.json();
        
        // Update diagnostics elements
        document.getElementById('diag-pca-var').textContent = `${(data.explained_variance * 100).toFixed(1)}%`;
        document.getElementById('diag-pca-dims').textContent = data.pca_components;
        document.getElementById('diag-kmeans-sil').textContent = data.final_silhouette.toFixed(4);
        document.getElementById('diag-dbscan-points').textContent = data.dbscan_noise_points.toLocaleString();
        document.getElementById('diag-dbscan-pct').textContent = `${(data.dbscan_noise_pct * 100).toFixed(1)}% of batch flagged as noise`;
        
        // Render Curves
        renderElbowPlot(data.kmeans_k_range, data.kmeans_inertias, data.optimal_k);
        renderSilhouettePlot(data.kmeans_k_range, data.kmeans_silhouettes, data.optimal_k);
        
        // Populate cluster profiles fingerprints
        populateClusterProfilesTable(data.cluster_profiles);
        
    } catch (err) {
        console.error("Models diagnostics error: ", err);
    }
}

function renderElbowPlot(kRange, inertias, optimalK) {
    const ctx = document.getElementById('curve-inertia').getContext('2d');
    if (charts['inertia-curve']) charts['inertia-curve'].destroy();
    
    // Add glowing shadow effect to line
    charts['inertia-curve'] = new Chart(ctx, {
        type: 'line',
        data: {
            labels: kRange,
            datasets: [{
                label: 'Inertia (Within WCSS)',
                data: inertias,
                borderColor: 'rgba(6, 180, 217, 0.8)',
                backgroundColor: 'rgba(6, 180, 217, 0.08)',
                borderWidth: 2,
                pointBackgroundColor: kRange.map(k => k === optimalK ? 'rgba(236, 72, 1 pink, 1)' : 'rgba(6, 180, 217, 1)'),
                pointRadius: kRange.map(k => k === optimalK ? 6 : 4),
                pointBorderColor: kRange.map(k => k === optimalK ? 'white' : 'rgba(6, 180, 217, 1)'),
                fill: true,
                tension: 0.3
            }]
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            plugins: { legend: { display: false } },
            scales: {
                x: {
                    title: { display: true, text: 'Number of Clusters (K)', color: 'rgba(255,255,255,0.4)' },
                    grid: { color: 'rgba(255, 255, 255, 0.04)' },
                    ticks: { color: 'rgba(255, 255, 255, 0.6)' }
                },
                y: {
                    title: { display: true, text: 'Inertia Metric', color: 'rgba(255,255,255,0.4)' },
                    grid: { color: 'rgba(255, 255, 255, 0.04)' },
                    ticks: { color: 'rgba(255, 255, 255, 0.6)' }
                }
            }
        }
    });
}

function renderSilhouettePlot(kRange, silhouettes, optimalK) {
    const ctx = document.getElementById('curve-silhouette').getContext('2d');
    if (charts['silhouette-curve']) charts['silhouette-curve'].destroy();
    
    charts['silhouette-curve'] = new Chart(ctx, {
        type: 'line',
        data: {
            labels: kRange,
            datasets: [{
                label: 'Silhouette Score',
                data: silhouettes,
                borderColor: 'rgba(147, 51, 234, 0.8)',
                backgroundColor: 'rgba(147, 51, 234, 0.08)',
                borderWidth: 2,
                pointBackgroundColor: kRange.map(k => k === optimalK ? 'rgba(236, 72, 153, 1)' : 'rgba(147, 51, 234, 1)'),
                pointRadius: kRange.map(k => k === optimalK ? 6 : 4),
                pointBorderColor: kRange.map(k => k === optimalK ? 'white' : 'rgba(147, 51, 234, 1)'),
                fill: true,
                tension: 0.3
            }]
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            plugins: { legend: { display: false } },
            scales: {
                x: {
                    title: { display: true, text: 'Number of Clusters (K)', color: 'rgba(255,255,255,0.4)' },
                    grid: { color: 'rgba(255, 255, 255, 0.04)' },
                    ticks: { color: 'rgba(255, 255, 255, 0.6)' }
                },
                y: {
                    title: { display: true, text: 'Silhouette Index', color: 'rgba(255,255,255,0.4)' },
                    grid: { color: 'rgba(255, 255, 255, 0.04)' },
                    ticks: { color: 'rgba(255, 255, 255, 0.6)' }
                }
            }
        }
    });
}

function populateClusterProfilesTable(profiles) {
    const tbody = document.getElementById('cluster-profiles-table-body');
    tbody.innerHTML = '';
    
    if (!profiles || profiles.length === 0) {
        tbody.innerHTML = `<tr><td colspan="10" style="text-align:center; color:var(--text-muted); padding:30px;">Cluster fingerprints missing. Fit K-Means first.</td></tr>`;
        return;
    }
    
    profiles.forEach(row => {
        const tr = document.createElement('tr');
        
        // Find cluster columns, handle structural naming inconsistencies
        const clusterId = row.cluster_kmeans !== undefined ? row.cluster_kmeans : row.cluster_kmeans_0;
        const countVal = row.txn_amount_count !== undefined ? row.txn_amount_count : row.txn_amount_count_0;
        const meanAmt = row.txn_amount_mean !== undefined ? row.txn_amount_mean : row.txn_amount_mean_0;
        const maxAmt = row.txn_amount_max !== undefined ? row.txn_amount_max : row.txn_amount_max_0;
        const mean7d = row.txn_count_7d_mean !== undefined ? row.txn_count_7d_mean : row.txn_count_7d_mean_0;
        const structuring = row.structuring_flag_mean !== undefined ? row.structuring_flag_mean : row.structuring_flag_mean_0;
        const highRisk = row.is_high_risk_country_mean !== undefined ? row.is_high_risk_country_mean : row.is_high_risk_country_mean_0;
        const kyc = row.kyc_risk_score_mean !== undefined ? row.kyc_risk_score_mean : row.kyc_risk_score_mean_0;
        const velSpike = row.velocity_spike_ratio_mean !== undefined ? row.velocity_spike_ratio_mean : row.velocity_spike_ratio_mean_0;
        const label = row.cluster_label || `Cluster ${clusterId}`;
        
        tr.innerHTML = `
            <td><div class="cluster-id-badge">${clusterId}</div></td>
            <td><strong style="color:var(--text-primary); font-family:'Outfit'">${label}</strong></td>
            <td style="font-family:'JetBrains Mono', monospace">${countVal.toLocaleString()}</td>
            <td style="font-family:'JetBrains Mono', monospace">$${meanAmt.toLocaleString(undefined, {maximumFractionDigits:0})}</td>
            <td style="font-family:'JetBrains Mono', monospace">$${maxAmt.toLocaleString(undefined, {maximumFractionDigits:0})}</td>
            <td style="font-family:'JetBrains Mono', monospace">${mean7d.toFixed(2)}</td>
            <td style="font-family:'JetBrains Mono', monospace; font-weight:700; color:${structuring > 0.4 ? 'var(--accent-pink)' : 'var(--text-muted)'}">${(structuring * 100).toFixed(1)}%</td>
            <td style="font-family:'JetBrains Mono', monospace; font-weight:700; color:${highRisk > 0.4 ? 'var(--accent-pink)' : 'var(--text-muted)'}">${(highRisk * 100).toFixed(1)}%</td>
            <td style="font-family:'JetBrains Mono', monospace">${kyc.toFixed(2)}</td>
            <td style="font-family:'JetBrains Mono', monospace; font-weight:700; color:${velSpike > 2.5 ? 'var(--accent-orange)' : 'var(--text-muted)'}">${velSpike.toFixed(2)}</td>
        `;
        tbody.appendChild(tr);
    });
}

// ----------------------------------------------------
// PIPELINE CONTROLS
// ----------------------------------------------------
async function retriggerBatchScoring() {
    const btn = document.getElementById('btn-retrigger-batch');
    btn.disabled = true;
    btn.textContent = "QUEUING ML JOB...";
    
    try {
        const response = await fetch('/api/retrigger', { method: 'POST' });
        if (!response.ok) throw new Error();
        
        btn.textContent = "RUNNING SCORING ENGINE...";
        
        // Poll status or wait and alert
        setTimeout(() => {
            btn.disabled = false;
            btn.textContent = "Retrigger Batch Run";
            alert("Nightly Batch Anomaly Scoring complete! Executive summaries and queue updated.");
            if (currentTab === 'dashboard') fetchStats();
            else if (currentTab === 'queue') updateQueue(0);
        }, 3000);
        
    } catch (err) {
        btn.disabled = false;
        btn.textContent = "Retrigger Batch Run";
        alert("Retrigger scoring job failed. Ensure FastAPI uvicorn instance is active.");
    }
}

// Initialize Application
document.addEventListener('DOMContentLoaded', () => {
    startClock();
    // Default Tab
    switchTab('dashboard');
    
    // Auto-fill form with normal preset
    loadPreset('normal');
});
