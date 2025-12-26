/**
 * Personal AI Data Lake - Interactive UI
 */

const API_BASE = 'http://localhost:8000';

// State
const state = {
    connected: false,
    ingestionHistory: [],
};

// DOM Elements
const elements = {
    // Status
    statusBadge: document.getElementById('statusBadge'),
    
    // Query
    queryInput: document.getElementById('queryInput'),
    queryBtn: document.getElementById('queryBtn'),
    useLlm: document.getElementById('useLlm'),
    retrievalMode: document.getElementById('retrievalMode'),
    resultsContainer: document.getElementById('resultsContainer'),
    
    // Ingest
    textSource: document.getElementById('textSource'),
    textContent: document.getElementById('textContent'),
    ingestTextBtn: document.getElementById('ingestTextBtn'),
    urlInput: document.getElementById('urlInput'),
    ingestUrlBtn: document.getElementById('ingestUrlBtn'),
    fileInput: document.getElementById('fileInput'),
    uploadZone: document.getElementById('uploadZone'),
    selectedFile: document.getElementById('selectedFile'),
    fileName: document.getElementById('fileName'),
    removeFile: document.getElementById('removeFile'),
    ingestFileBtn: document.getElementById('ingestFileBtn'),
    historyList: document.getElementById('historyList'),
    
    // Browse
    vectorCount: document.getElementById('vectorCount'),
    bm25Count: document.getElementById('bm25Count'),
    embeddingModel: document.getElementById('embeddingModel'),
    llmModel: document.getElementById('llmModel'),
    chunkSize: document.getElementById('chunkSize'),
    chunkOverlap: document.getElementById('chunkOverlap'),
    topKVectors: document.getElementById('topKVectors'),
    topKBm25: document.getElementById('topKBm25'),
    hybridAlpha: document.getElementById('hybridAlpha'),
    
    // Toast
    toastContainer: document.getElementById('toastContainer'),
};

// =========================================
// Initialization
// =========================================

document.addEventListener('DOMContentLoaded', () => {
    initNavigation();
    initQueryTab();
    initIngestTab();
    checkHealth();
    
    // Periodic health check
    setInterval(checkHealth, 30000);
});

// =========================================
// Navigation
// =========================================

function initNavigation() {
    document.querySelectorAll('.nav-btn').forEach(btn => {
        btn.addEventListener('click', () => {
            const tabId = btn.dataset.tab;
            
            // Update nav buttons
            document.querySelectorAll('.nav-btn').forEach(b => b.classList.remove('active'));
            btn.classList.add('active');
            
            // Update tab content
            document.querySelectorAll('.tab-content').forEach(t => t.classList.remove('active'));
            document.getElementById(`${tabId}Tab`).classList.add('active');
            
            // Load data for browse tab
            if (tabId === 'browse') {
                loadStats();
            }
        });
    });
}

// =========================================
// Health Check
// =========================================

async function checkHealth() {
    try {
        const response = await fetch(`${API_BASE}/health`);
        const data = await response.json();
        
        state.connected = data.status === 'healthy';
        updateStatusBadge(true, data.status);
        
        // Load initial stats if connected
        if (state.connected) {
            loadStats();
        }
    } catch (error) {
        state.connected = false;
        updateStatusBadge(false, 'Disconnected');
    }
}

function updateStatusBadge(connected, status) {
    elements.statusBadge.className = 'status-badge ' + (connected ? 'connected' : 'error');
    elements.statusBadge.querySelector('.status-text').textContent = 
        connected ? `System ${status}` : 'Disconnected';
}

// =========================================
// Stats / Browse Tab
// =========================================

async function loadStats() {
    try {
        const response = await fetch(`${API_BASE}/health/stats`);
        const data = await response.json();
        
        // Update stats
        elements.vectorCount.textContent = data.vector_store.document_count;
        elements.bm25Count.textContent = data.bm25_index.document_count;
        elements.embeddingModel.textContent = data.settings.embedding_model.split('/').pop();
        elements.llmModel.textContent = data.settings.ollama_model;
        
        // Update config
        elements.chunkSize.textContent = data.settings.chunk_size;
        elements.chunkOverlap.textContent = data.settings.chunk_overlap;
        elements.topKVectors.textContent = data.settings.top_k_vectors;
        elements.topKBm25.textContent = data.settings.top_k_bm25;
        elements.hybridAlpha.textContent = data.settings.hybrid_alpha;
    } catch (error) {
        console.error('Failed to load stats:', error);
    }
}

// =========================================
// Query Tab
// =========================================

function initQueryTab() {
    // Enter key to search
    elements.queryInput.addEventListener('keypress', (e) => {
        if (e.key === 'Enter') {
            performQuery();
        }
    });
    
    // Search button
    elements.queryBtn.addEventListener('click', performQuery);
}

async function performQuery() {
    const question = elements.queryInput.value.trim();
    if (!question) {
        showToast('Please enter a question', 'error');
        return;
    }
    
    const useLlm = elements.useLlm.checked;
    const retrievalMode = elements.retrievalMode.value;
    
    // Show loading
    elements.resultsContainer.innerHTML = `
        <div class="loading-state">
            <div class="loading-spinner"></div>
            <p>${useLlm ? 'Generating AI answer...' : 'Searching documents...'}</p>
        </div>
    `;
    
    try {
        const response = await fetch(`${API_BASE}/query/ask`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
                question,
                top_k: 5,
                retrieval_mode: retrievalMode,
                use_llm: useLlm,
            }),
        });
        
        if (!response.ok) {
            throw new Error('Query failed');
        }
        
        const data = await response.json();
        displayResults(data);
        
    } catch (error) {
        console.error('Query error:', error);
        elements.resultsContainer.innerHTML = `
            <div class="empty-state">
                <div class="empty-icon" style="color: var(--accent-error)">
                    <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5">
                        <circle cx="12" cy="12" r="10"/>
                        <line x1="15" y1="9" x2="9" y2="15"/>
                        <line x1="9" y1="9" x2="15" y2="15"/>
                    </svg>
                </div>
                <h3>Query Failed</h3>
                <p>Make sure the server is running and try again</p>
            </div>
        `;
        showToast('Query failed. Check server connection.', 'error');
    }
}

function displayResults(data) {
    let html = '';
    
    // AI Answer
    if (data.answer) {
        html += `
            <div class="ai-answer">
                <div class="ai-answer-header">
                    <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
                        <path d="M12 2a10 10 0 1 0 10 10H12V2z"/>
                        <path d="M12 2a10 10 0 0 1 10 10"/>
                    </svg>
                    <span>AI Answer</span>
                </div>
                <div class="ai-answer-content">${escapeHtml(data.answer)}</div>
            </div>
        `;
    }
    
    // Documents header
    if (data.retrieved_documents && data.retrieved_documents.length > 0) {
        html += `
            <div class="documents-header">
                <h4>Retrieved Documents</h4>
                <span class="documents-count">${data.retrieved_documents.length} sources</span>
            </div>
        `;
        
        // Document cards
        data.retrieved_documents.forEach(doc => {
            const source = doc.metadata?.source || doc.metadata?.filename || 'Unknown';
            const shortSource = source.length > 50 ? '...' + source.slice(-47) : source;
            
            html += `
                <div class="document-card">
                    <div class="document-meta">
                        <span class="document-source" title="${escapeHtml(source)}">${escapeHtml(shortSource)}</span>
                        <div class="document-scores">
                            ${doc.vector_score > 0 ? `<span class="score-badge vector">V: ${doc.vector_score.toFixed(3)}</span>` : ''}
                            ${doc.bm25_score > 0 ? `<span class="score-badge bm25">B: ${doc.bm25_score.toFixed(3)}</span>` : ''}
                        </div>
                    </div>
                    <div class="document-content">${escapeHtml(truncate(doc.content, 400))}</div>
                </div>
            `;
        });
    } else {
        html += `
            <div class="empty-state">
                <div class="empty-icon">
                    <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5">
                        <circle cx="11" cy="11" r="8"/>
                        <path d="M21 21l-4.35-4.35"/>
                    </svg>
                </div>
                <h3>No Documents Found</h3>
                <p>Try a different search query or ingest some documents first</p>
            </div>
        `;
    }
    
    elements.resultsContainer.innerHTML = html;
}

// =========================================
// Ingest Tab
// =========================================

function initIngestTab() {
    // Ingest sub-tabs
    document.querySelectorAll('.ingest-tab').forEach(tab => {
        tab.addEventListener('click', () => {
            const panelId = tab.dataset.ingest;
            
            document.querySelectorAll('.ingest-tab').forEach(t => t.classList.remove('active'));
            tab.classList.add('active');
            
            document.querySelectorAll('.ingest-panel').forEach(p => p.classList.remove('active'));
            document.getElementById(`${panelId}Panel`).classList.add('active');
        });
    });
    
    // Text ingestion
    elements.ingestTextBtn.addEventListener('click', ingestText);
    
    // URL ingestion
    elements.ingestUrlBtn.addEventListener('click', ingestUrl);
    
    // File upload
    elements.uploadZone.addEventListener('click', () => elements.fileInput.click());
    elements.fileInput.addEventListener('change', handleFileSelect);
    elements.removeFile.addEventListener('click', clearFileSelection);
    elements.ingestFileBtn.addEventListener('click', ingestFile);
    
    // Drag and drop
    elements.uploadZone.addEventListener('dragover', (e) => {
        e.preventDefault();
        elements.uploadZone.classList.add('dragover');
    });
    
    elements.uploadZone.addEventListener('dragleave', () => {
        elements.uploadZone.classList.remove('dragover');
    });
    
    elements.uploadZone.addEventListener('drop', (e) => {
        e.preventDefault();
        elements.uploadZone.classList.remove('dragover');
        
        if (e.dataTransfer.files.length > 0) {
            elements.fileInput.files = e.dataTransfer.files;
            handleFileSelect();
        }
    });
}

async function ingestText() {
    const source = elements.textSource.value.trim() || 'direct_text';
    const text = elements.textContent.value.trim();
    
    if (!text) {
        showToast('Please enter some text content', 'error');
        return;
    }
    
    elements.ingestTextBtn.disabled = true;
    elements.ingestTextBtn.innerHTML = '<span>Processing...</span>';
    
    try {
        const response = await fetch(`${API_BASE}/ingest/text`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
                text,
                source_name: source,
            }),
        });
        
        const data = await response.json();
        
        if (response.ok) {
            addToHistory({
                success: true,
                source,
                type: 'text',
                chunks: data.chunks_created,
            });
            
            elements.textSource.value = '';
            elements.textContent.value = '';
            
            showToast(`Ingested ${data.chunks_created} chunks successfully!`, 'success');
            loadStats();
        } else {
            throw new Error(data.detail || 'Ingestion failed');
        }
        
    } catch (error) {
        console.error('Ingest error:', error);
        addToHistory({
            success: false,
            source,
            type: 'text',
            error: error.message,
        });
        showToast(error.message, 'error');
    } finally {
        elements.ingestTextBtn.disabled = false;
        elements.ingestTextBtn.innerHTML = `
            <span>Ingest Text</span>
            <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
                <polyline points="20,6 9,17 4,12"/>
            </svg>
        `;
    }
}

async function ingestUrl() {
    const url = elements.urlInput.value.trim();
    
    if (!url) {
        showToast('Please enter a URL', 'error');
        return;
    }
    
    if (!url.startsWith('http://') && !url.startsWith('https://')) {
        showToast('URL must start with http:// or https://', 'error');
        return;
    }
    
    elements.ingestUrlBtn.disabled = true;
    elements.ingestUrlBtn.innerHTML = '<span>Fetching...</span>';
    
    try {
        const response = await fetch(`${API_BASE}/ingest/url`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ url }),
        });
        
        const data = await response.json();
        
        if (response.ok) {
            addToHistory({
                success: true,
                source: url,
                type: 'url',
                chunks: data.chunks_created,
            });
            
            elements.urlInput.value = '';
            
            showToast(`Ingested ${data.chunks_created} chunks from URL!`, 'success');
            loadStats();
        } else {
            throw new Error(data.detail || 'URL ingestion failed');
        }
        
    } catch (error) {
        console.error('URL ingest error:', error);
        addToHistory({
            success: false,
            source: url,
            type: 'url',
            error: error.message,
        });
        showToast(error.message, 'error');
    } finally {
        elements.ingestUrlBtn.disabled = false;
        elements.ingestUrlBtn.innerHTML = `
            <span>Ingest URL</span>
            <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
                <polyline points="20,6 9,17 4,12"/>
            </svg>
        `;
    }
}

function handleFileSelect() {
    const file = elements.fileInput.files[0];
    if (file) {
        elements.fileName.textContent = file.name;
        elements.selectedFile.style.display = 'flex';
        elements.uploadZone.style.display = 'none';
        elements.ingestFileBtn.disabled = false;
    }
}

function clearFileSelection() {
    elements.fileInput.value = '';
    elements.selectedFile.style.display = 'none';
    elements.uploadZone.style.display = 'flex';
    elements.ingestFileBtn.disabled = true;
}

async function ingestFile() {
    const file = elements.fileInput.files[0];
    if (!file) return;
    
    elements.ingestFileBtn.disabled = true;
    elements.ingestFileBtn.innerHTML = '<span>Uploading...</span>';
    
    const formData = new FormData();
    formData.append('file', file);
    
    try {
        const response = await fetch(`${API_BASE}/ingest/upload`, {
            method: 'POST',
            body: formData,
        });
        
        const data = await response.json();
        
        if (response.ok) {
            addToHistory({
                success: true,
                source: file.name,
                type: 'file',
                chunks: data.chunks_created,
            });
            
            clearFileSelection();
            
            showToast(`Ingested ${data.chunks_created} chunks from file!`, 'success');
            loadStats();
        } else {
            throw new Error(data.detail || 'File upload failed');
        }
        
    } catch (error) {
        console.error('File ingest error:', error);
        addToHistory({
            success: false,
            source: file.name,
            type: 'file',
            error: error.message,
        });
        showToast(error.message, 'error');
    } finally {
        elements.ingestFileBtn.disabled = false;
        elements.ingestFileBtn.innerHTML = `
            <span>Upload & Ingest</span>
            <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
                <polyline points="20,6 9,17 4,12"/>
            </svg>
        `;
    }
}

function addToHistory(item) {
    state.ingestionHistory.unshift(item);
    if (state.ingestionHistory.length > 10) {
        state.ingestionHistory.pop();
    }
    renderHistory();
}

function renderHistory() {
    if (state.ingestionHistory.length === 0) {
        elements.historyList.innerHTML = '<p class="history-empty">No documents ingested yet</p>';
        return;
    }
    
    let html = '';
    state.ingestionHistory.forEach(item => {
        const icon = item.success ? 
            `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
                <polyline points="20,6 9,17 4,12"/>
            </svg>` :
            `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
                <line x1="18" y1="6" x2="6" y2="18"/>
                <line x1="6" y1="6" x2="18" y2="18"/>
            </svg>`;
        
        const shortSource = item.source.length > 40 ? 
            item.source.slice(0, 37) + '...' : item.source;
        
        html += `
            <div class="history-item">
                <div class="history-item-info">
                    <div class="history-icon ${item.success ? 'success' : 'error'}">
                        ${icon}
                    </div>
                    <div class="history-details">
                        <span class="history-source" title="${escapeHtml(item.source)}">${escapeHtml(shortSource)}</span>
                        <span class="history-meta">${item.type}${item.error ? ' • ' + item.error : ''}</span>
                    </div>
                </div>
                ${item.success ? `<span class="history-chunks">${item.chunks} chunks</span>` : ''}
            </div>
        `;
    });
    
    elements.historyList.innerHTML = html;
}

// =========================================
// Toast Notifications
// =========================================

function showToast(message, type = 'info') {
    const toast = document.createElement('div');
    toast.className = `toast ${type}`;
    
    const icons = {
        success: `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
            <path d="M22 11.08V12a10 10 0 1 1-5.93-9.14"/>
            <polyline points="22,4 12,14.01 9,11.01"/>
        </svg>`,
        error: `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
            <circle cx="12" cy="12" r="10"/>
            <line x1="15" y1="9" x2="9" y2="15"/>
            <line x1="9" y1="9" x2="15" y2="15"/>
        </svg>`,
        info: `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
            <circle cx="12" cy="12" r="10"/>
            <line x1="12" y1="16" x2="12" y2="12"/>
            <line x1="12" y1="8" x2="12.01" y2="8"/>
        </svg>`,
    };
    
    toast.innerHTML = `
        <div class="toast-icon">${icons[type]}</div>
        <span class="toast-message">${escapeHtml(message)}</span>
    `;
    
    elements.toastContainer.appendChild(toast);
    
    // Auto remove
    setTimeout(() => {
        toast.classList.add('hiding');
        setTimeout(() => toast.remove(), 300);
    }, 4000);
}

// =========================================
// Utilities
// =========================================

function escapeHtml(text) {
    const div = document.createElement('div');
    div.textContent = text;
    return div.innerHTML;
}

function truncate(text, length) {
    if (text.length <= length) return text;
    return text.slice(0, length) + '...';
}

