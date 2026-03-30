document.addEventListener('DOMContentLoaded', () => {
    
    // DOM Elements
    const signalList = document.getElementById('signal-list');
    const activeCount = document.getElementById('active-count');
    const mainPlaceholder = document.getElementById('main-placeholder');
    const signalIntel = document.getElementById('signal-intel');
    
    // Detailed View Elements
    const intelTitle = document.getElementById('intel-title');
    const agentLogicText = document.getElementById('agent-logic-text');
    const recommendedActionText = document.getElementById('recommended-action-text');
    const revenueLiftValue = document.getElementById('revenue-lift-value');
    const flightsContainer = document.getElementById('flights-container');
    
    // State
    let signalsData = [];
    
    // Initialization
    fetchSignals();
    
    async function fetchSignals() {
        try {
            const res = await fetch('/api/signals');
            const data = await res.json();
            signalsData = data.signals;
            
            // Update counts
            const countBadge = document.getElementById('active-count');
            if (countBadge) {
                countBadge.textContent = `(${signalsData.length} ACTIVE)`;
            }
            
            renderSidebar(signalsData);
            
            const searchInput = document.getElementById('signal-search');
            if (searchInput) {
                searchInput.addEventListener('input', (e) => {
                    const query = e.target.value.toLowerCase();
                    const filtered = signalsData.filter(s => 
                        s.title.toLowerCase().includes(query) || 
                        s.location.toLowerCase().includes(query)
                    );
                    renderSidebar(filtered);
                });
            }
        } catch (error) {
            console.error(error);
            document.getElementById('signal-list').innerHTML = `<p style="padding: 16px; color: var(--danger);">Failed to load signals. Ensure backend is running.</p>`;
        }
    }
    
    function renderSidebar(signals) {
        signalList.innerHTML = '';
        activeCount.textContent = `(${signals.length} ACTIVE)`;
        
        signals.forEach((sig, idx) => {
            const card = document.createElement('div');
            card.className = `signal-card impact-${sig.impact}`;
            card.dataset.id = sig.id;
            
            card.innerHTML = `
                <div class="signal-index">${idx + 1}. ${sig.title}</div>
                <div class="signal-details">${sig.location} | ${sig.date}</div>
                <div class="signal-impact">IMPACT: ${sig.impact} (${sig.impact_score})</div>
            `;
            
            card.addEventListener('click', () => {
                // Remove active class from all
                document.querySelectorAll('.signal-card').forEach(c => c.classList.remove('active'));
                card.classList.add('active');
                
                // Fetch Detailed info
                loadSignalDetails(sig.id);
            });
            
            signalList.appendChild(card);
        });
    }
    
    async function loadSignalDetails(id) {
        mainPlaceholder.classList.add('hidden');
        signalIntel.classList.remove('hidden');
        
        // Show loading state implicitly or fetch directly
        try {
            const res = await fetch(`/api/signals/${id}`);
            const data = await res.json();
            renderSelectedSignal(data);
        } catch (e) {
            console.error(e);
        }
    }
    
    function renderSelectedSignal(data) {
        intelTitle.textContent = `SELECTED: ${data.title} | ${data.location}`;
        agentLogicText.textContent = data.agent_logic || "Analyzing context...";
        recommendedActionText.textContent = data.recommended_action || "Awaiting calculation.";
        revenueLiftValue.textContent = `$${data.estimated_revenue_lift}`;
        
        flightsContainer.innerHTML = '';
        
        if (!data.flights || data.flights.length === 0) {
            flightsContainer.innerHTML = '<div style="padding:16px;color:#64748b;">No flights heavily impacted yet. Horizon Scout is monitoring.</div>';
            return;
        }
        
        data.flights.forEach(f => {
            const fCard = document.createElement('div');
            fCard.className = 'flight-row-card';
            
            // Build Table Rows
            let tableRows = '';
            let logicText = '';
            
            f.classes.forEach(cls => {
                let changeStr = cls.ml_change_pct || 'N/A';
                
                tableRows += `
                    <tr>
                        <td>${cls.display_class}</td>
                        <td>$${Math.round(cls.apiq_current_price).toLocaleString()}</td>
                        <td>${Math.round(cls.load_factor * 100)}%</td>
                        <td class="change-text">${changeStr}</td>
                    </tr>
                `;
                logicText += `<p class="agent-logic-p">${cls.agent_logic}</p>`;
            });
            
            fCard.innerHTML = `
                <div class="flight-header" style="cursor: pointer; justify-content: space-between;" onclick="this.nextElementSibling.classList.toggle('hidden'); const arrow = this.querySelector('.arrow-icon'); if(arrow.style.transform === 'rotate(-90deg)'){ arrow.style.transform = 'rotate(0deg)'; } else { arrow.style.transform = 'rotate(-90deg)'; }">
                    <div style="display: flex; align-items: center;">
                        FLIGHT ${f.flight_id} | ${f.route} | ${f.date} | STATUS: <span class="status-dot"></span> ${f.status}
                    </div>
                    <svg class="arrow-icon" width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" style="transition: 0.2s; transform: rotate(0deg);"><polyline points="6 9 12 15 18 9"></polyline></svg>
                </div>
                <div class="flight-body">
                    <div class="table-wrap">
                        <table>
                            <thead>
                                <tr>
                                    <th>FARE CLASS</th>
                                    <th>CURRENT PRICE</th>
                                    <th>LOAD FACTOR</th>
                                    <th>ML REC PRICE</th>
                                    <th>CHANGE</th>
                                </tr>
                            </thead>
                            <tbody>
                                ${tableRows}
                            </tbody>
                        </table>
                    </div>
                    <div class="agent-logic-sidebar">
                        <div class="agent-logic-title">Agent Logic per Class:</div>
                        ${logicText}
                    </div>
                </div>
            `;
            
            flightsContainer.appendChild(fCard);
        });
    }
    
    // Globals for inline onclick
    window.takeClassAction = function(btnElement, flightId, className, action) {
        // Hit single-action API to register in terminal
        fetch('/api/action', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ flight_id: flightId, class_name: className, action: action })
        }).catch(e => console.error(e));
        
        // Swap button for a badge
        btnElement.outerHTML = `<span class="status-badge status-done">✅ Accepted</span>`;
    };
    
    document.getElementById('btn-approve').addEventListener('click', () => {
        const activeCard = document.querySelector('.signal-card.active');
        if (activeCard) {
            const eventId = activeCard.dataset.id;
            // Hit mass action API to compile big execution block in terminal
            fetch('/api/mass-action', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ event_id: eventId })
            }).catch(e => console.error(e));
            
            activeCard.classList.remove('status-declined');
            activeCard.classList.add('status-approved');
            
            alert("✅ Orchestrating sync to Delta APIQ engine. Strategies Applied.");
        }
    });

    document.getElementById('btn-decline').addEventListener('click', () => {
        const activeCard = document.querySelector('.signal-card.active');
        if (activeCard) {
            const eventId = activeCard.dataset.id;
            // Hit decline API to log to terminal
            fetch('/api/decline', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ event_id: eventId })
            }).catch(e => console.error(e));

            activeCard.classList.remove('status-approved');
            activeCard.classList.add('status-declined');
            alert("❌ Strategies Declined. Horizon Scout will ignore this event.");
        }
    });
});
