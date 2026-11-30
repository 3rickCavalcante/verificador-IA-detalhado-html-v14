// ==================== DETECTOR DE IA PARA PORTUGUÊS ====================
// Substitui completamente a lógica anterior de características/k-NN
// Modelo: Detecting-ai/pt-ai-detector (BERT fine-tuned para português)
// Executa no navegador via Transformers.js

let classifierPipeline = null;
let isModelLoading = false;

// ==================== INICIALIZAÇÃO DO MODELO ====================
async function initClassifier(onProgress) {
    if (classifierPipeline) return;
    if (isModelLoading) {
        // Aguarda carregamento em andamento
        while (isModelLoading) {
            await new Promise(r => setTimeout(r, 500));
        }
        return;
    }
    isModelLoading = true;
    
    const pipeline = window.__pipeline;
    if (!pipeline) {
        throw new Error('Biblioteca Transformers.js não carregada. Verifique o index.html.');
    }
    
    try {
        classifierPipeline = await pipeline(
            'text-classification',
            'Detecting-ai/pt-ai-detector',
            {
                dtype: 'q8',
                progress_callback: (info) => {
                    if (onProgress && info.status === 'progress') {
                        onProgress(info.progress, info.file);
                    }
                }
            }
        );
    } finally {
        isModelLoading = false;
    }
}

// ==================== DIVISÃO DO TEXTO ====================
// O modelo tem limite de tokens, artigos longos precisam ser divididos
// Recomenda-se dividir por parágrafos, cada trecho não superior a ~400 caracteres
function splitIntoChunks(text, maxLen = 400) {
    const paragraphs = text.split(/\n+/);
    const chunks = [];
    let current = '';
    
    for (const p of paragraphs) {
        const trimmed = p.trim();
        if (!trimmed) continue;
        
        if (current.length + trimmed.length + 1 < maxLen) {
            current += (current ? '\n' : '') + trimmed;
        } else {
            if (current.trim()) chunks.push(current.trim());
            // Se um parágrafo único já ultrapassar maxLen, divide por sentenças
            if (trimmed.length > maxLen) {
                const sentences = trimmed.split(/(?<=[.!?])\s+/);
                let sentCurrent = '';
                for (const s of sentences) {
                    if (sentCurrent.length + s.length + 1 < maxLen) {
                        sentCurrent += (sentCurrent ? ' ' : '') + s;
                    } else {
                        if (sentCurrent.trim()) chunks.push(sentCurrent.trim());
                        sentCurrent = s;
                    }
                }
                if (sentCurrent.trim()) chunks.push(sentCurrent.trim());
            } else {
                current = trimmed;
            }
        }
    }
    if (current.trim()) chunks.push(current.trim());
    return chunks;
}

// ==================== CLASSIFICAÇÃO PRINCIPAL ====================
async function classifyTextBERT(text, onProgress) {
    await initClassifier((pct, file) => {
        if (onProgress) onProgress(pct, `Baixando modelo: ${file || ''}`);
    });
    
    const chunks = splitIntoChunks(text, 400).filter(c => c.length >= 20);
    if (chunks.length === 0) {
        throw new Error('Nenhum trecho de texto válido para análise (mínimo 20 caracteres por trecho).');
    }
    
    const results = [];
    for (let i = 0; i < chunks.length; i++) {
        if (onProgress) {
            onProgress(30 + Math.round((i / chunks.length) * 60), `Analisando trecho ${i + 1}/${chunks.length}...`);
        }
        const output = await classifierPipeline(chunks[i]);
        // Saída: [{ label: 'Human'|'AI', score: number }]
        results.push(output[0]);
    }
    
    // Agregação: proporção de trechos classificados como IA × confiança média
    let aiCount = 0;
    let aiScoreSum = 0;
    let humanCount = 0;
    
    for (const r of results) {
        const label = (r.label || '').toLowerCase();
        if (label === 'ai' || label === 'label_1') {
            aiCount++;
            aiScoreSum += r.score;
        } else {
            humanCount++;
        }
    }
    
    const aiRatio = aiCount / results.length;
    const avgAiConfidence = aiCount > 0 ? aiScoreSum / aiCount : 0;
    const aiProb = Math.round(aiRatio * avgAiConfidence * 100);
    
    return {
        humanProb: 100 - aiProb,
        aiProb: aiProb,
        confidence: Math.min(0.95, Math.abs(aiRatio - 0.5) * 2),
        chunksAnalyzed: results.length,
        aiChunks: aiCount,
        humanChunks: humanCount
    };
}

// ==================== DOM ELEMENTOS (mesmos do original) ====================
const textInput = document.getElementById('textInput');
const analyzeBtn = document.getElementById('analyzeBtn');
const clearBtn = document.getElementById('clearBtn');
const helpBtn = document.getElementById('helpBtn');
const loadingDiv = document.getElementById('loading');
const resultsContainer = document.getElementById('resultsContainer');
const charCountSpan = document.getElementById('charCount');
const academicLevel = document.getElementById('academicLevel');
const subjectArea = document.getElementById('subjectArea');
const expectedLength = document.getElementById('expectedLength');
const contextIndicator = document.getElementById('contextIndicator');
const humanProbabilityBar = document.getElementById('humanProbabilityBar');
const humanProbabilityValue = document.getElementById('humanProbabilityValue');
const aiProbabilityValue = document.getElementById('aiProbabilityValue');
const confidenceBadgeSpan = document.querySelector('#confidenceBadge span');
const verdictTitle = document.getElementById('verdictTitle');
const verdictDescription = document.getElementById('verdictDescription');
const alertsList = document.getElementById('alertsList');
const advancedMetricsDiv = document.getElementById('advancedMetrics');
const analysisGrid = document.getElementById('analysisGrid');
const textPreview = document.getElementById('textPreview');
const recommendationsList = document.getElementById('recommendationsList');
const toggleAnalysisBtn = document.getElementById('toggleAnalysis');
const analysisContent = document.getElementById('analysisContent');
const generateReportBtn = document.getElementById('generateReportBtn');
const exportDataBtn = document.getElementById('exportDataBtn');
const saveAnalysisBtn = document.getElementById('saveAnalysisBtn');
const helpModal = document.getElementById('helpModal');
const closeHelpModal = document.getElementById('closeHelpModal');
const progressFill = document.getElementById('progressFill');
const progressText = document.getElementById('progressText');

let currentAnalysis = null;

// ==================== AUXILIARES ====================
function updateCharCount() {
    charCountSpan.textContent = textInput.value.length;
}

function updateContextIndicator() {
    const levelText = {
        undergrad: 'Graduação',
        masters: 'Mestrado',
        doctoral: 'Doutorado',
        researcher: 'Pesquisador'
    }[academicLevel.value] || 'Mestrado';
    const areaText = {
        humanities: 'Humanidades',
        social: 'Ciências Sociais',
        natural: 'Ciências Naturais',
        applied: 'Ciências Aplicadas'
    }[subjectArea.value] || 'Ciências Sociais';
    contextIndicator.innerHTML = `<i class="fas fa-info-circle"></i><span>Modo: ${levelText} em ${areaText} — Modelo BERT para português</span>`;
}

function showLoading() {
    loadingDiv.style.display = 'flex';
    resultsContainer.style.opacity = '0.5';
    progressFill.style.width = '0%';
    progressText.textContent = 'Inicializando...';
}

function updateProgress(percent, msg) {
    progressFill.style.width = `${Math.min(100, percent)}%`;
    progressText.textContent = msg;
}

function hideLoading() {
    loadingDiv.style.display = 'none';
    resultsContainer.style.opacity = '1';
}

// ==================== EXIBIÇÃO DE RESULTADOS ====================
function displayResults(humanProb, aiProb, confidence, textAnalyzed, meta) {
    humanProbabilityBar.style.width = `${humanProb}%`;
    humanProbabilityValue.textContent = `${Math.round(humanProb)}%`;
    aiProbabilityValue.textContent = `${Math.round(aiProb)}%`;
    
    const marker = document.getElementById('probabilityMarker');
    const markerLabel = document.getElementById('markerLabel');
    let pos = Math.min(95, Math.max(5, humanProb));
    marker.style.left = `${pos}%`;
    markerLabel.textContent = `${Math.round(humanProb)}%`;
    confidenceBadgeSpan.textContent = `CONFIANÇA: ${Math.round(confidence * 100)}%`;
    
    // Veredito
    if (humanProb > 70) {
        verdictTitle.textContent = 'PROVÁVEL AUTORIA HUMANA';
        verdictDescription.textContent = `O modelo identificou ${meta ? meta.humanChunks : 0} trechos como humanos e ${meta ? meta.aiChunks : 0} como IA.`;
    } else if (humanProb > 40) {
        verdictTitle.textContent = 'RESULTADO MISTO — ANÁLISE MANUAL RECOMENDADA';
        verdictDescription.textContent = `Trechos classificados como IA: ${meta ? meta.aiChunks : 0}/${meta ? meta.chunksAnalyzed : 0}. Não trate como conclusivo.`;
    } else {
        verdictTitle.textContent = 'ALTA PROBABILIDADE DE USO DE IA';
        verdictDescription.textContent = `O modelo identificou ${meta ? meta.aiChunks : 0}/${meta ? meta.chunksAnalyzed : 0} trechos como gerados por IA.`;
    }
    
    // Aviso legal obrigatório (não removível)
    const verdictBox = document.getElementById('verdictBox');
    const existingWarning = document.getElementById('legalWarning');
    if (existingWarning) existingWarning.remove();
    const warning = document.createElement('div');
    warning.id = 'legalWarning';
    warning.style.cssText = 'background:#fff3cd; border:1px solid #ffc107; border-radius:8px; padding:10px; margin-bottom:12px; font-size:0.85rem; color:#856404;';
    warning.innerHTML = '<i class="fas fa-exclamation-triangle"></i> <strong>Este resultado NÃO é prova.</strong> Detectores de IA têm precisão limitada em textos acadêmicos reais. Não utilize como base única para decisões disciplinares.';
    verdictBox.prepend(warning);
    
    generateAlerts(humanProb, aiProb, textAnalyzed);
    generateAdvancedMetrics(humanProb, aiProb, textAnalyzed, meta);
    generateDetailedAnalysis(humanProb, aiProb, textAnalyzed, meta);
    generateRecommendations(humanProb);
}

function generateAlerts(humanProb, aiProb, text) {
    const wordCount = text.split(/\s+/).length;
    const expected = parseInt(expectedLength.value) || 3000;
    const alerts = [];
    
    if (aiProb > 80) {
        alerts.push({ icon:'fas fa-exclamation-triangle', text:'Probabilidade alta de IA. Verificação cruzada necessária.', type:'critical' });
    } else if (aiProb > 60) {
        alerts.push({ icon:'fas fa-chart-line', text:'Fortes indícios de automação. Analisar consistência manualmente.', type:'warning' });
    } else if (humanProb > 80) {
        alerts.push({ icon:'fas fa-check-circle', text:'Padrões humanos consistentes detectados pelo modelo.', type:'success' });
    }
    
    alertsList.innerHTML = alerts.length 
        ? alerts.map(a => `<div class="alert-item alert-${a.type}"><i class="${a.icon}"></i><span>${a.text}</span></div>`).join('')
        : '<div class="alert-item alert-info"><i class="fas fa-check-circle"></i><span>Nenhum alerta significativo.</span></div>';
}

function generateAdvancedMetrics(humanProb, aiProb, text, meta) {
    const words = text.split(/\s+/).filter(w => w.length > 0);
    const metrics = [
        { label:'Trechos Analisados', value: meta ? `${meta.chunksAnalyzed}` : '—', icon:'fas fa-layer-group' },
        { label:'Trechos como IA', value: meta ? `${meta.aiChunks}` : '—', icon:'fas fa-robot' },
        { label:'Trechos Humanos', value: meta ? `${meta.humanChunks}` : '—', icon:'fas fa-user' },
        { label:'Total de Palavras', value: `${words.length}`, icon:'fas fa-text-height' }
    ];
    advancedMetricsDiv.innerHTML = metrics.map(m => `
        <div class="metric-card">
            <div class="metric-icon"><i class="${m.icon}"></i></div>
            <div class="metric-info">
                <div class="metric-label">${m.label}</div>
                <div class="metric-value">${m.value}</div>
            </div>
        </div>
    `).join('');
}

function generateDetailedAnalysis(humanProb, aiProb, text, meta) {
    let items = [];
    
    if (meta && meta.chunksAnalyzed > 0) {
        const aiPct = Math.round((meta.aiChunks / meta.chunksAnalyzed) * 100);
        items.push({
            icon: 'fas fa-robot',
            title: 'Proporção de Trechos com IA',
            desc: `${meta.aiChunks} de ${meta.chunksAnalyzed} trechos (${aiPct}%) foram classificados como gerados por IA.`
        });
    }
    
    items.push({
        icon: 'fas fa-language',
        title: 'Modelo Utilizado',
        desc: 'BERT fine-tuned especificamente para português (Detecting-ai/pt-ai-detector).'
    });
    
    items.push({
        icon: 'fas fa-exclamation-circle',
        title: 'Limitação Importante',
        desc: 'Textos acadêmicos formais podem gerar falsos positivos. Sempre confirme manualmente.'
    });
    
    analysisGrid.innerHTML = items.map(i => `
        <div class="analysis-item">
            <div class="analysis-icon"><i class="${i.icon}"></i></div>
            <div class="analysis-text"><strong>${i.title}</strong><br><span>${i.desc}</span></div>
        </div>
    `).join('');
    
    const preview = text.length > 500 ? text.substring(0, 500) + '...' : text;
    textPreview.innerHTML = `<p>${preview.replace(/\n/g, '<br>')}</p>`;
}

function generateRecommendations(humanProb) {
    let recs = [];
    if (humanProb < 40) {
        recs = [
            '🔍 Realize uma entrevista oral sobre o conteúdo com o aluno.',
            '📚 Solicite uma versão anotada com comentários pessoais do processo de escrita.',
            '⚖️ Use esta análise apenas como indicativo, nunca como prova definitiva.'
        ];
    } else if (humanProb < 70) {
        recs = [
            '📝 Peça ao aluno que explique oralmente partes específicas do texto.',
            '🔎 Compare com trabalhos anteriores do mesmo estudante.',
            '📊 Utilize outras ferramentas complementares (verificação de referências, etc.).'
        ];
    } else {
        recs = [
            '✅ O modelo indica padrões humanos, mas isso não garante autoria.',
            '📖 Recomende que o aluno continue desenvolvendo sua escrita acadêmica.'
        ];
    }
    recs.push('📌 Nenhum detector é 100% preciso. Decisões devem considerar o contexto completo.');
    recommendationsList.innerHTML = recs.map(r => `<div class="recommendation-item"><i class="fas fa-lightbulb"></i><span>${r}</span></div>`).join('');
}

// ==================== ANÁLISE PRINCIPAL ====================
async function performAnalysis() {
    let text = textInput.value.trim();
    if (!text) {
        alert('Insira um texto ou faça upload de um arquivo.');
        return;
    }
    if (text.length < 100) {
        alert('Texto muito curto (mínimo 100 caracteres).');
        return;
    }
    
    showLoading();
    updateProgress(5, 'Verificando modelo...');
    
    try {
        const result = await classifyTextBERT(text, (pct, msg) => {
            updateProgress(pct, msg);
        });
        
        updateProgress(95, 'Gerando resultados...');
        displayResults(result.humanProb, result.aiProb, result.confidence, text, {
            chunksAnalyzed: result.chunksAnalyzed,
            aiChunks: result.aiChunks,
            humanChunks: result.humanChunks
        });
        
        currentAnalysis = {
            text: text.substring(0, 500),
            humanProb: result.humanProb,
            aiProb: result.aiProb,
            chunksAnalyzed: result.chunksAnalyzed,
            aiChunks: result.aiChunks,
            humanChunks: result.humanChunks,
            fullText: text
        };
        
        updateProgress(100, 'Concluído!');
        setTimeout(hideLoading, 600);
    } catch (err) {
        console.error(err);
        hideLoading();
        alert(`Erro na análise: ${err.message}\n\nVerifique sua conexão com a internet (o modelo precisa ser baixado na primeira vez).`);
    }
}

// ==================== INICIALIZAÇÃO ====================
function init() {
    updateCharCount();
    updateContextIndicator();
    
    textInput.addEventListener('input', updateCharCount);
    academicLevel.addEventListener('change', updateContextIndicator);
    subjectArea.addEventListener('change', updateContextIndicator);
    expectedLength.addEventListener('input', updateContextIndicator);
    
    analyzeBtn.addEventListener('click', performAnalysis);
    
    clearBtn.addEventListener('click', () => {
        textInput.value = '';
        updateCharCount();
        window.location.reload();
    });
    
    helpBtn.addEventListener('click', () => helpModal.style.display = 'flex');
    closeHelpModal.addEventListener('click', () => helpModal.style.display = 'none');
    window.addEventListener('click', (e) => {
        if (e.target === helpModal) helpModal.style.display = 'none';
    });
    
    toggleAnalysisBtn.addEventListener('click', () => {
        const isVisible = analysisContent.style.display !== 'none';
        analysisContent.style.display = isVisible ? 'none' : 'block';
        toggleAnalysisBtn.innerHTML = isVisible ? '<i class="fas fa-chevron-down"></i> Expandir' : '<i class="fas fa-chevron-up"></i> Recolher';
    });
    analysisContent.style.display = 'block';
    
    // Upload de arquivos
    const uploadArea = document.getElementById('uploadArea');
    const fileInput = document.getElementById('fileInput');
    if (uploadArea && fileInput) {
        uploadArea.addEventListener('click', () => fileInput.click());
        uploadArea.addEventListener('dragover', e => {
            e.preventDefault();
            uploadArea.classList.add('drag-over');
        });
        uploadArea.addEventListener('dragleave', () => uploadArea.classList.remove('drag-over'));
        uploadArea.addEventListener('drop', async e => {
            e.preventDefault();
            uploadArea.classList.remove('drag-over');
            const file = e.dataTransfer.files[0];
            if (file) await processFile(file);
        });
        fileInput.addEventListener('change', async e => {
            if (e.target.files.length) await processFile(e.target.files[0]);
        });
    }
    
    async function processFile(file) {
        const ext = file.name.split('.').pop().toLowerCase();
        let content = '';
        try {
            if (ext === 'txt') {
                content = await file.text();
            } else if (ext === 'pdf') {
                const arrayBuffer = await file.arrayBuffer();
                const pdf = await pdfjsLib.getDocument({ data: arrayBuffer }).promise;
                let full = '';
                for (let i = 1; i <= pdf.numPages; i++) {
                    const page = await pdf.getPage(i);
                    const txt = await page.getTextContent();
                    full += txt.items.map(t => t.str).join(' ') + '\n';
                }
                content = full;
            } else if (ext === 'docx') {
                const arrayBuffer = await file.arrayBuffer();
                const result = await mammoth.extractRawText({ arrayBuffer });
                content = result.value;
            } else {
                alert('Formato não suportado. Use PDF, DOCX ou TXT.');
                return;
            }
            textInput.value = content;
            updateCharCount();
        } catch (err) {
            alert('Erro ao ler o arquivo: ' + err.message);
        }
    }
    
    // Relatório PDF
    generateReportBtn.addEventListener('click', () => {
        if (!currentAnalysis) {
            alert('Nenhuma análise realizada.');
            return;
        }
        const { jsPDF } = window.jspdf;
        const doc = new jsPDF();
        doc.setFontSize(16);
        doc.text('Relatório de Detecção de IA (Português)', 20, 20);
        doc.setFontSize(11);
        doc.text(`Data: ${new Date().toLocaleString()}`, 20, 32);
        doc.text(`Probabilidade Humana: ${Math.round(currentAnalysis.humanProb)}%`, 20, 42);
        doc.text(`Probabilidade IA: ${Math.round(currentAnalysis.aiProb)}%`, 20, 52);
        doc.text(`Trechos analisados: ${currentAnalysis.chunksAnalyzed}`, 20, 62);
        doc.text(`Trechos classificados como IA: ${currentAnalysis.aiChunks}`, 20, 72);
        doc.setFontSize(9);
        doc.setTextColor(180, 0, 0);
        doc.text('AVISO: Este resultado não constitui prova de uso de IA. Decisões disciplinares', 20, 88);
        doc.text('devem ser baseadas em entrevistas e análise do processo de escrita.', 20, 94);
        doc.setTextColor(0, 0, 0);
        doc.setFontSize(11);
        doc.text('Prévia do texto:', 20, 108);
        const preview = (currentAnalysis.fullText || '').substring(0, 400);
        doc.setFontSize(10);
        doc.text(preview, 20, 118, { maxWidth: 170 });
        doc.save(`relatorio_ia_${Date.now()}.pdf`);
    });
    
    // Exportar JSON
    exportDataBtn.addEventListener('click', () => {
        if (!currentAnalysis) {
            alert('Nenhuma análise para exportar.');
            return;
        }
        const data = {
            timestamp: new Date().toISOString(),
            modelo: 'Detecting-ai/pt-ai-detector',
            humanProb: currentAnalysis.humanProb,
            aiProb: currentAnalysis.aiProb,
            chunksAnalyzed: currentAnalysis.chunksAnalyzed,
            aiChunks: currentAnalysis.aiChunks,
            humanChunks: currentAnalysis.humanChunks,
            textPreview: currentAnalysis.text
        };
        const blob = new Blob([JSON.stringify(data, null, 2)], { type: 'application/json' });
        const url = URL.createObjectURL(blob);
        const a = document.createElement('a');
        a.href = url;
        a.download = `analise_ia_${Date.now()}.json`;
        a.click();
        URL.revokeObjectURL(url);
    });
    
    // Salvar histórico
    saveAnalysisBtn.addEventListener('click', () => {
        if (!currentAnalysis) {
            alert('Nada para salvar.');
            return;
        }
        const history = JSON.parse(localStorage.getItem('ia_detector_history') || '[]');
        history.push({
            ...currentAnalysis,
            timestamp: Date.now()
        });
        if (history.length > 100) history.shift();
        localStorage.setItem('ia_detector_history', JSON.stringify(history));
        alert('Análise salva no histórico local.');
    });
}

window.addEventListener('DOMContentLoaded', init);
