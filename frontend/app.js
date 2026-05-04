const featureDisplayNames = {
    "isactivemember": "Is Active Member",
    "numofproducts": "Num Of Products",
    "age": "Age",
    "creditscore": "Credit Score",
    "balance": "Balance",
    "balance_salary_ratio": "Balance Salary Ratio",
    "credit_per_age": "Credit Per Age",
    "avg_transaction": "Avg Transaction",
    "spending_index": "Spending Index",
    "total_spent": "Total Spent",
    "estimatedsalary": "Estimated Salary",
    "complaint_velocity": "Complaint Velocity",
    "trans_count": "Trans Count",
    "avg_satisfaction": "Avg Satisfaction",
    "tenure": "Tenure",
    "ticket_count": "Ticket Count",
    "hascrcard": "Has Credit Card",
    "is_high_risk": "Is High Risk"
};

const featureRankings = {
    "dt0.75.080_churn_model.pkl": ["isactivemember", "numofproducts", "age", "creditscore", "balance", "balance_salary_ratio", "credit_per_age", "avg_transaction", "spending_index", "total_spent", "estimatedsalary", "complaint_velocity", "trans_count", "avg_satisfaction", "tenure", "ticket_count", "hascrcard", "is_high_risk"],
    "dt0.650.91_churn_model.pkl": ["isactivemember", "age", "numofproducts", "creditscore", "avg_satisfaction", "complaint_velocity", "spending_index", "credit_per_age", "balance_salary_ratio", "ticket_count", "trans_count", "avg_transaction", "total_spent", "estimatedsalary", "hascrcard", "balance", "tenure", "is_high_risk"],
    "xgb_smote_model.pkl": ["isactivemember", "age", "numofproducts", "is_high_risk", "credit_per_age", "creditscore", "trans_count", "tenure", "avg_satisfaction", "ticket_count", "balance_salary_ratio", "complaint_velocity", "balance", "spending_index", "estimatedsalary", "avg_transaction", "total_spent", "hascrcard"],
    "rf_precision_model.pkl": ["isactivemember", "numofproducts", "age", "credit_per_age", "creditscore", "is_high_risk", "tenure", "avg_satisfaction", "trans_count", "balance_salary_ratio", "balance", "ticket_count", "avg_transaction", "estimatedsalary", "total_spent", "complaint_velocity", "spending_index", "hascrcard"],
    "nn_model.pkl": null  // Neural networks do not expose feature importance
};

const defaultRanking = Object.keys(featureDisplayNames).sort();

function renderFeatures(ranking) {
    const container = document.getElementById('features-container');
    if (!container) return;
    container.innerHTML = '';
    ranking.forEach((key, index) => {
        const pill = document.createElement('span');
        pill.className = 'feature-pill';
        // Add a number to show importance order (if not default)
        const isDefault = ranking === defaultRanking;
        pill.textContent = isDefault ? featureDisplayNames[key] : `${index + 1}. ${featureDisplayNames[key]}`;
        container.appendChild(pill);
    });
}

document.addEventListener('DOMContentLoaded', () => {
    renderFeatures(defaultRanking);
});

async function runEvaluation() {
    const campaignBudget = document.getElementById('campaign-budget').value;
    const churnCost = document.getElementById('churn-cost').value;
    const totalCustomers = document.getElementById('total-customers').value;
    const submitBtn = document.querySelector('#evaluation-form button');

    // UI Loading state
    submitBtn.textContent = 'Evaluating...';
    submitBtn.disabled = true;

    try {
        const response = await fetch('http://127.0.0.1:8000/api/evaluate', {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json'
            },
            body: JSON.stringify({
                campaign_budget: parseFloat(campaignBudget),
                churn_cost: parseFloat(churnCost),
                total_customers: parseFloat(totalCustomers)
            })
        });

        if (!response.ok) {
            const errData = await response.json();
            throw new Error(errData.detail || 'Failed to fetch data from backend');
        }

        const data = await response.json();
        renderResults(data.results);
    } catch (error) {
        console.error(error);
        alert(error.message || 'Error communicating with backend. Ensure FastAPI server is running.');
    } finally {
        submitBtn.textContent = 'Evaluate Models';
        submitBtn.disabled = false;
    }
}

document.getElementById('evaluation-form').addEventListener('submit', async (e) => {
    e.preventDefault();
    await runEvaluation();
});

function renderResults(results) {
    const resultsSection = document.getElementById('results-section');
    const modelsContainer = document.getElementById('models-container');
    const warningBanner = document.getElementById('mock-warning');

    // Clear previous results
    modelsContainer.innerHTML = '';
    
    // Check if mock
    if (results.length > 0 && results[0].is_mock) {
        warningBanner.classList.remove('hidden');
    } else {
        warningBanner.classList.add('hidden');
    }

    results.forEach((res, index) => {
        // If there was an error evaluating the model
        if (res.error) {
            const errorCard = document.createElement('div');
            errorCard.className = 'model-card';
            errorCard.innerHTML = `
                <div class="model-name">${res.model_name}</div>
                <div class="metric-group">
                    <span class="metric-label" style="color: var(--danger)">Error:</span>
                    <span class="metric-value">${res.error}</span>
                </div>
            `;
            modelsContainer.appendChild(errorCard);
            return;
        }

        const isBest = index === 0;
        
        const modelNameMap = {
            'dt0.75.080_churn_model.pkl': 'Decision Tree Balanced',
            'xgb_smote_model.pkl': 'XGB balanced',
            'dt0.650.91_churn_model.pkl': 'Decision Tree Aggressive',
            'rf_precision_model.pkl': 'Random Forest Conservative',
            'nn_model.pkl': 'Neural Network'
        };
        const displayName = modelNameMap[res.model_name] || res.model_name;
        
        const card = document.createElement('div');
        card.className = `model-card ${isBest ? 'best' : ''}`;
        card.dataset.modelName = res.model_name; // Store to identify later
        
        let savingsHtml = '';
        if (res.savings > 0) {
            savingsHtml = `<div class="savings">+ $${res.savings.toLocaleString()} Savings</div>`;
        } else {
            savingsHtml = `<div class="savings negative">- $${Math.abs(res.savings).toLocaleString()} Loss</div>`;
        }

        card.innerHTML = `
            ${isBest ? '<div class="best-badge">Best Choice</div>' : ''}
            <div class="model-name">${displayName}</div>
            
            <div class="metric-group" style="padding-bottom: 10px; border-bottom: 1px solid var(--glass-border); margin-bottom: 15px;">
                <span class="metric-label" style="color: var(--accent); font-weight: bold;">Precision:</span>
                <span class="metric-value" style="color: var(--accent); font-weight: bold;">${(res.metrics.precision * 100).toFixed(1)}%</span>
            </div>
            <div class="metric-group" style="padding-bottom: 10px; border-bottom: 1px solid var(--glass-border); margin-bottom: 15px;">
                <span class="metric-label" style="color: var(--accent); font-weight: bold;">Recall:</span>
                <span class="metric-value" style="color: var(--accent); font-weight: bold;">${(res.metrics.recall * 100).toFixed(1)}%</span>
            </div>

            <div class="metric-group" style="margin-top: 15px; padding-top: 10px; border-top: 1px solid rgba(255,255,255,0.05);">
                <div style="font-size: 0.7rem; color: var(--text-secondary); margin-bottom: 8px; text-transform: uppercase; letter-spacing: 1px;">Sample results for 100,000 data rows:</div>
            </div>

            <div class="metric-group">
                <span class="metric-label">True Positives (Retained)</span>
                <span class="metric-value">${res.metrics.tp.toLocaleString()}</span>
            </div>
            <div class="metric-group">
                <span class="metric-label">False Positives (Wasted Ad)</span>
                <span class="metric-value">${res.metrics.fp.toLocaleString()}</span>
            </div>
            <div class="metric-group">
                <span class="metric-label">False Negatives (Missed Churn)</span>
                <span class="metric-value">${res.metrics.fn.toLocaleString()}</span>
            </div>
            <div class="metric-group">
                <span class="metric-label">True Negatives (Safe)</span>
                <span class="metric-value">${res.metrics.tn.toLocaleString()}</span>
            </div>

            <div class="cost-highlight">
                <div class="metric-label">Expected Total Cost</div>
                <div class="cost-value">$${res.cost.toLocaleString()}</div>
                ${savingsHtml}
            </div>
            
            <div style="margin-top: 1.5rem; text-align: center;">
                <a href="http://localhost:8000/api/download/${res.model_name}" class="download-link" download>
                    <span style="margin-right: 5px;">📥</span> Download .pkl File
                </a>
            </div>
        `;
        
        card.style.cursor = 'pointer';
        card.addEventListener('click', () => {
            document.querySelectorAll('.model-card').forEach(c => c.classList.remove('selected-card'));
            card.classList.add('selected-card');

            const ranking = featureRankings[res.model_name];
            const container = document.getElementById('features-container');
            const section = document.querySelector('.features-section');

            if (ranking === null) {
                // Neural network: no feature importance available
                container.innerHTML = '<div style="color: var(--text-secondary); font-size: 0.95rem; padding: 0.5rem 0;">⚡ Feature importance ranking is not available for Neural Network models. Neural networks learn complex non-linear patterns that cannot be directly mapped to individual feature scores.</div>';
            } else {
                renderFeatures(ranking || defaultRanking);
            }
            
            // Highlight the section briefly to show it changed
            section.style.transition = 'background-color 0.3s ease';
            section.style.backgroundColor = 'rgba(59, 130, 246, 0.2)';
            setTimeout(() => {
                section.style.backgroundColor = 'var(--glass-bg)';
            }, 300);
        });
        
        // Add cascade animation delay
        card.style.animation = `fadeInUp 0.5s ease-out ${index * 0.1}s both`;
        modelsContainer.appendChild(card);
    });

    resultsSection.classList.remove('hidden');
    // Scroll to results
    resultsSection.scrollIntoView({ behavior: 'smooth', block: 'start' });

    // Reset strategy buttons state
    document.querySelectorAll('.strategy-btn').forEach(btn => btn.classList.remove('active'));
}

// Strategy Buttons Logic
document.querySelectorAll('.strategy-btn').forEach(btn => {
    btn.addEventListener('click', async (e) => {
        // Remove active from all
        document.querySelectorAll('.strategy-btn').forEach(b => b.classList.remove('active'));
        // Add active to clicked
        e.target.classList.add('active');

        // Auto evaluate if not evaluated yet
        const resultsSection = document.getElementById('results-section');
        if (resultsSection.classList.contains('hidden')) {
            await runEvaluation();
        }

        const strategy = e.target.dataset.strategy;
        let targetModels = [];

        if (strategy === 'aggressive') {
            targetModels = ['dt0.650.91_churn_model.pkl'];
        } else if (strategy === 'balanced') {
            targetModels = ['xgb_smote_model.pkl', 'dt0.75.080_churn_model.pkl'];
        } else if (strategy === 'conservative') {
            targetModels = ['rf_precision_model.pkl'];
        }

        let scrolled = false;

        // Highlight the target model cards
        document.querySelectorAll('.model-card').forEach(card => {
            // Remove previous highlights
            card.classList.remove('selected-card');
            const oldBadge = card.querySelector('.recommended-badge');
            if (oldBadge) oldBadge.remove();

            if (targetModels.includes(card.dataset.modelName)) {
                card.classList.add('selected-card');
                const badge = document.createElement('div');
                badge.className = 'recommended-badge';
                badge.textContent = '🌟 Recommended';
                card.appendChild(badge);
                
                // Trigger features ranking update for the primary model
                if (!scrolled) {
                    const ranking = featureRankings[card.dataset.modelName] || defaultRanking;
                    renderFeatures(ranking);
                    card.scrollIntoView({ behavior: 'smooth', block: 'center' });
                    scrolled = true;
                }
            }
        });
    });
});
