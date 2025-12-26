// Main Application JavaScript
class SignLanguageApp {
    constructor() {
        this.isRunning = false;
        this.sentenceUpdateInterval = null;
        this.stats = {
            totalSigns: 0,
            wordCount: 0,
            accuracy: 0
        };
        
        this.init();
    }
    
    init() {
        // Get DOM elements
        this.elements = {
            startBtn: document.getElementById('startBtn'),
            stopBtn: document.getElementById('stopBtn'),
            clearBtn: document.getElementById('clearBtn'),
            speakBtn: document.getElementById('speakBtn'),
            statusText: document.getElementById('statusText'),
            statusIndicator: document.querySelector('.status-dot'),
            currentSign: document.querySelector('.sign-text'),
            confidence: document.getElementById('confidence'),
            sentenceOutput: document.getElementById('sentenceOutput'),
            totalSigns: document.getElementById('totalSigns'),
            wordCount: document.getElementById('wordCount'),
            accuracy: document.getElementById('accuracy'),
            systemStatus: document.getElementById('systemStatus'),
            ttsRate: document.getElementById('ttsRate'),
            ttsVolume: document.getElementById('ttsVolume'),
            rateValue: document.getElementById('rateValue'),
            volumeValue: document.getElementById('volumeValue'),
            modelIndicator: document.getElementById('modelIndicator'),
            modelText: document.getElementById('modelText')
        };
        
        // Attach event listeners
        this.attachEventListeners();
        
        // Check system health
        this.checkHealth();
        
        // Update sentence periodically
        this.startSentenceUpdates();
    }
    
    attachEventListeners() {
        // Control buttons
        this.elements.startBtn.addEventListener('click', () => this.start());
        this.elements.stopBtn.addEventListener('click', () => this.stop());
        this.elements.clearBtn.addEventListener('click', () => this.clearSentence());
        this.elements.speakBtn.addEventListener('click', () => this.speakSentence());
        
        // Settings
        this.elements.ttsRate.addEventListener('input', (e) => {
            this.elements.rateValue.textContent = e.target.value;
            this.updateSettings();
        });
        
        this.elements.ttsVolume.addEventListener('input', (e) => {
            this.elements.volumeValue.textContent = e.target.value + '%';
            this.updateSettings();
        });
    }
    
    async checkHealth() {
        try {
            const response = await fetch('/health');
            const data = await response.json();
            
            if (data.model_exists) {
                this.elements.modelIndicator.classList.add('loaded');
                this.elements.modelText.textContent = 'Loaded';
            } else {
                this.elements.modelIndicator.classList.add('error');
                this.elements.modelText.textContent = 'Not Found';
                this.showNotification('Model not found. Please train the model first.', 'warning');
            }
            
            this.elements.systemStatus.textContent = 'Ready';
        } catch (error) {
            console.error('Health check failed:', error);
            this.elements.modelIndicator.classList.add('error');
            this.elements.modelText.textContent = 'Error';
            this.elements.systemStatus.textContent = 'Error';
        }
    }
    
    async start() {
        try {
            const response = await fetch('/start', {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json'
                }
            });
            
            if (response.ok) {
                this.isRunning = true;
                this.elements.startBtn.disabled = true;
                this.elements.stopBtn.disabled = false;
                this.elements.statusText.textContent = 'Running';
                this.elements.statusIndicator.classList.add('active');
                this.elements.systemStatus.textContent = 'Running';
                this.showNotification('Recognition started!', 'success');
            }
        } catch (error) {
            console.error('Start failed:', error);
            this.showNotification('Failed to start recognition', 'error');
        }
    }
    
    async stop() {
        try {
            const response = await fetch('/stop', {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json'
                }
            });
            
            if (response.ok) {
                this.isRunning = false;
                this.elements.startBtn.disabled = false;
                this.elements.stopBtn.disabled = true;
                this.elements.statusText.textContent = 'Stopped';
                this.elements.statusIndicator.classList.remove('active');
                this.elements.systemStatus.textContent = 'Stopped';
                this.showNotification('Recognition stopped', 'info');
            }
        } catch (error) {
            console.error('Stop failed:', error);
            this.showNotification('Failed to stop recognition', 'error');
        }
    }
    
    async clearSentence() {
        try {
            const response = await fetch('/clear_sentence', {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json'
                }
            });
            
            if (response.ok) {
                this.elements.sentenceOutput.textContent = 'Sentence cleared...';
                this.elements.currentSign.textContent = '-';
                this.elements.confidence.textContent = '0%';
                this.stats.totalSigns = 0;
                this.stats.wordCount = 0;
                this.updateStats();
                this.showNotification('Sentence cleared', 'info');
            }
        } catch (error) {
            console.error('Clear failed:', error);
        }
    }
    
    async speakSentence() {
        try {
            const sentence = this.elements.sentenceOutput.textContent;
            
            if (sentence && sentence !== 'Sentence will appear here...') {
                const response = await fetch('/speak', {
                    method: 'POST',
                    headers: {
                        'Content-Type': 'application/json'
                    },
                    body: JSON.stringify({ text: sentence })
                });
                
                if (response.ok) {
                    this.showNotification('Speaking...', 'info');
                }
            }
        } catch (error) {
            console.error('Speak failed:', error);
        }
    }
    
    async updateSettings() {
        try {
            const settings = {
                tts_rate: parseInt(this.elements.ttsRate.value),
                tts_volume: parseInt(this.elements.ttsVolume.value) / 100
            };
            
            await fetch('/settings', {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json'
                },
                body: JSON.stringify(settings)
            });
        } catch (error) {
            console.error('Settings update failed:', error);
        }
    }
    
    startSentenceUpdates() {
        // Update sentence every 500ms
        this.sentenceUpdateInterval = setInterval(() => {
            this.updateSentence();
        }, 500);
    }
    
    async updateSentence() {
        try {
            const response = await fetch('/get_sentence');
            const data = await response.json();
            
            if (data.sentence && data.sentence !== '') {
                this.elements.sentenceOutput.textContent = data.sentence;
                
                // Update stats
                const words = data.sentence.split(' ');
                this.stats.wordCount = words.length;
                this.stats.totalSigns = words.length;
                this.updateStats();
            }
        } catch (error) {
            // Silently fail - not critical
        }
    }
    
    updateStats() {
        this.elements.totalSigns.textContent = this.stats.totalSigns;
        this.elements.wordCount.textContent = this.stats.wordCount;
        
        // Calculate dummy accuracy (in real app, this would come from backend)
        const accuracy = this.stats.totalSigns > 0 ? 
            Math.min(95, 75 + Math.random() * 20).toFixed(0) : 0;
        this.elements.accuracy.textContent = accuracy + '%';
    }
    
    showNotification(message, type = 'info') {
        // Simple console notification (can be enhanced with toast notifications)
        const colors = {
            success: '✅',
            error: '❌',
            warning: '⚠️',
            info: 'ℹ️'
        };
        
        console.log(`${colors[type]} ${message}`);
        
        // Could add toast notification library here
    }
}

// Initialize app when DOM is loaded
document.addEventListener('DOMContentLoaded', () => {
    const app = new SignLanguageApp();
});
