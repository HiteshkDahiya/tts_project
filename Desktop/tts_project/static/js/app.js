// Global state
let currentAudioFilename = null;
let clonedAudioFilename = null;
let qaAudioFilename = null;
let conversationHistory = [];
let continuousMode = true;
let assistantSpeaking = false;
let conversationActive = false;
let slidersManuallyChanged = false;

const languageSelect = document.getElementById("language-select");


// DOM Elements
const textInput = document.getElementById('text-input');
const charCount = document.getElementById('char-count');
const voiceSelect = document.getElementById('voice-select');
const generateBtn = document.getElementById('generate-btn');
const resultContainer = document.getElementById('result-container');
const audioPlayer = document.getElementById('audio-player');
const downloadBtn = document.getElementById('download-btn');
const durationInfo = document.getElementById('duration-info');
const loadingOverlay = document.getElementById('loading-overlay');
const statusText = document.getElementById('status-text');

// Clone tab elements
const cloneTextInput = document.getElementById('clone-text-input');
const referenceAudio = document.getElementById('reference-audio');
const fileName = document.getElementById('file-name');
const cloneBtn = document.getElementById('clone-btn');
const cloneResultContainer = document.getElementById('clone-result-container');
const cloneAudioPlayer = document.getElementById('clone-audio-player');
const cloneDownloadBtn = document.getElementById('clone-download-btn');

// Q&A tab elements
const questionInput = document.getElementById('question-input');
const askBtn = document.getElementById('ask-btn');
const qaResultContainer = document.getElementById('qa-result-container');
const answerText = document.getElementById('answer-text');
const qaAudioPlayer = document.getElementById('qa-audio-player');
const qaDownloadBtn = document.getElementById('qa-download-btn');
const conversationHistoryDiv = document.getElementById('conversation-history');

// Slider elements
const alphaSlider = document.getElementById('alpha-slider');
const alphaValue = document.getElementById('alpha-value');
const betaSlider = document.getElementById('beta-slider');
const betaValue = document.getElementById('beta-value');
const stepsSlider = document.getElementById('steps-slider');
const stepsValue = document.getElementById('steps-value');
const embeddingSlider = document.getElementById('embedding-slider');
const embeddingValue = document.getElementById('embedding-value');

// Clone sliders
const cloneAlphaSlider = document.getElementById('clone-alpha-slider');
const cloneAlphaValue = document.getElementById('clone-alpha-value');
const cloneBetaSlider = document.getElementById('clone-beta-slider');
const cloneBetaValue = document.getElementById('clone-beta-value');

// Initialize
document.addEventListener('DOMContentLoaded', () => {
    loadVoices();
    checkHealth();
    setupEventListeners();
});

// Setup event listeners
function setupEventListeners() {
    // Tab switching
    document.querySelectorAll('.tab-button').forEach(button => {
        button.addEventListener('click', () => switchTab(button.dataset.tab));
    });

    // Character counter
    textInput.addEventListener('input', updateCharCount);

    // Slider value updates WITH manual change tracking
    alphaSlider.addEventListener('input', (e) => {
        alphaValue.textContent = e.target.value;
        slidersManuallyChanged = true;
    });
    betaSlider.addEventListener('input', (e) => {
        betaValue.textContent = e.target.value;
        slidersManuallyChanged = true;
    });
    stepsSlider.addEventListener('input', (e) => {
        stepsValue.textContent = e.target.value;
        slidersManuallyChanged = true;
    });
    embeddingSlider.addEventListener('input', (e) => {
        embeddingValue.textContent = e.target.value;
        slidersManuallyChanged = true;
    });
    languageSelect.addEventListener("change", () => {
        if (recognition) {
            recognition.lang = languageSelect.value === "hi" ? "hi-IN" : "en-US";
            console.log("Speech recognition language set to:", recognition.lang);
        }
    });


    voiceSelect.addEventListener('change', () => {
        // When user selects a preset, use its values (reset sliders to preset values)
        // You'll need to implement this part to set slider values to the preset's values
        slidersManuallyChanged = false;
    });
    // Clone sliders
    cloneAlphaSlider.addEventListener('input', (e) => {
        cloneAlphaValue.textContent = e.target.value;
    });
    cloneBetaSlider.addEventListener('input', (e) => {
        cloneBetaValue.textContent = e.target.value;
    });

    // File input
    referenceAudio.addEventListener('change', (e) => {
        if (e.target.files.length > 0) {
            fileName.textContent = e.target.files[0].name;
        } else {
            fileName.textContent = 'Choose audio file...';
        }
    });

    // Generate button - MAKE SURE THIS IS CONNECTED
    if (generateBtn) {
        generateBtn.addEventListener('click', generateSpeech);
        console.log("Generate button event listener added");
    } else {
        console.error("Generate button not found!");
    }

    // Clone button
    cloneBtn.addEventListener('click', cloneVoice);

    // Download buttons
    downloadBtn.addEventListener('click', () => downloadAudio(currentAudioFilename));
    cloneDownloadBtn.addEventListener('click', () => downloadAudio(clonedAudioFilename));
    qaDownloadBtn.addEventListener('click', () => downloadAudio(qaAudioFilename));
    
    // Ask button
    askBtn.addEventListener('click', askQuestion);
    
    // Enter key support for question input
    questionInput.addEventListener('keypress', (e) => {
        if (e.key === 'Enter' && !e.shiftKey) {
            e.preventDefault();
            askQuestion();
        }
    });
    
    // Reset slider flag when voice preset changes
    if (voiceSelect) {
        voiceSelect.addEventListener('change', () => {
            slidersManuallyChanged = false;
            console.log("Voice preset changed, resetting manual change flag");
        });
    }
}

// Tab switching
function switchTab(tabName) {
    console.log(`Switching to tab: ${tabName}`);
    
    // Update tab buttons
    document.querySelectorAll('.tab-button').forEach(btn => {
        btn.classList.remove('active');
    });
    const activeBtn = document.querySelector(`[data-tab="${tabName}"]`);
    if (activeBtn) {
        activeBtn.classList.add('active');
    }

    // Update tab content
    document.querySelectorAll('.tab-content').forEach(content => {
        content.classList.remove('active');
    });
    const activeTab = document.getElementById(`${tabName}-tab`);
    if (activeTab) {
        activeTab.classList.add('active');
    }
}

// Update character count
function updateCharCount() {
    charCount.textContent = textInput.value.length;
}

// Load available voices
async function loadVoices() {
    try {
        const response = await fetch('/api/voices');
        const voices = await response.json();
        
        voiceSelect.innerHTML = '';
        voices.forEach(voice => {
            const option = document.createElement('option');
            option.value = voice.id;
            option.textContent = `${voice.name} - ${voice.description}`;
            voiceSelect.appendChild(option);
        });
    } catch (error) {
        console.error('Error loading voices:', error);
        showNotification('Failed to load voices', 'error');
    }
}

// Check health
async function checkHealth() {
    try {
        const response = await fetch('/api/health');
        const data = await response.json();
        
        if (data.status === 'healthy') {
            statusText.textContent = `Ready (${data.device})`;
        } else {
            statusText.textContent = 'Error';
            showNotification('System not ready', 'error');
        }
    } catch (error) {
        console.error('Health check failed:', error);
        statusText.textContent = 'Offline';
    }
}

// Generate speech
async function generateSpeech() {
    console.log("Generate button clicked!");
    
    const text = textInput.value.trim();
    
    if (!text) {
        showNotification('Please enter some text', 'error');
        return;
    }

    // ALWAYS send all parameters - backend will decide what to use
    const params = {
        text: text,
        speaker_id: parseInt(voiceSelect.value),
        language: languageSelect.value,

        // Only send slider values IF user changed them
        alpha: slidersManuallyChanged ? parseFloat(alphaSlider.value) : null,
        beta: slidersManuallyChanged ? parseFloat(betaSlider.value) : null,
        diffusion_steps: slidersManuallyChanged ? parseInt(stepsSlider.value) : null,
        embedding_scale: slidersManuallyChanged ? parseFloat(embeddingSlider.value) : null
    };


    showLoading(true);
    generateBtn.disabled = true;
    if (resultContainer) {
        resultContainer.style.display = 'none';
    }

    try {
        const response = await fetch('/api/synthesize', {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json'
            },
            body: JSON.stringify(params)
        });

        const data = await response.json();
        console.log("Response received:", data);

        if (data.success) {
            // Set audio source
            const audioBlob = base64ToBlob(data.audio, 'audio/wav');
            const audioUrl = URL.createObjectURL(audioBlob);
            audioPlayer.src = audioUrl;
            audioPlayer.playbackRate = 1.00;
            
            // Update info
            currentAudioFilename = data.filename;
            if (durationInfo) {
                durationInfo.textContent = `Duration: ${data.duration.toFixed(2)}s | Sample Rate: ${data.sample_rate}Hz`;
            }
            
            // Show result
            if (resultContainer) {
                resultContainer.style.display = 'block';
                resultContainer.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
            }
            
            showNotification('Audio generated successfully!', 'success');
        } else {
            showNotification(data.error || 'Generation failed', 'error');
        }
    } catch (error) {
        console.error('Error:', error);
        showNotification('Failed to generate audio', 'error');
    } finally {
        showLoading(false);
        generateBtn.disabled = false;
        
        // Reset the flag after generation
        slidersManuallyChanged = false;
    }
}

// Clone voice
async function cloneVoice() {
    const text = cloneTextInput.value.trim();
    const audioFile = referenceAudio.files[0];

    if (!text) {
        showNotification('Please enter some text', 'error');
        return;
    }

    if (!audioFile) {
        showNotification('Please upload a reference audio file', 'error');
        return;
    }

    const formData = new FormData();
    formData.append('text', text);
    formData.append('reference_audio', audioFile);
    formData.append('alpha', cloneAlphaSlider.value);
    formData.append('beta', cloneBetaSlider.value);

    showLoading(true);
    cloneBtn.disabled = true;
    cloneResultContainer.style.display = 'none';

    try {
        const response = await fetch('/api/clone', {
            method: 'POST',
            body: formData
        });

        const data = await response.json();

        if (data.success) {
            // Set audio source
            await loadVoices();
            const audioBlob = base64ToBlob(data.audio, 'audio/wav');
            const audioUrl = URL.createObjectURL(audioBlob);
            cloneAudioPlayer.src = audioUrl;
            
            // Update info
            clonedAudioFilename = data.filename;
            
            // Show result
            cloneResultContainer.style.display = 'block';
            cloneResultContainer.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
            
            showNotification('Voice cloned successfully!', 'success');
        } else {
            showNotification(data.error || 'Cloning failed', 'error');
        }
    } catch (error) {
        console.error('Error:', error);
        showNotification('Failed to clone voice', 'error');
    } finally {
        showLoading(false);
        cloneBtn.disabled = false;
    }
}

// Download audio
function downloadAudio(filename) {
    if (!filename) return;
    
    const link = document.createElement('a');
    link.href = `/api/download/${filename}`;
    link.download = filename;
    document.body.appendChild(link);
    link.click();
    document.body.removeChild(link);
}

// Helper: Convert base64 to Blob
function base64ToBlob(base64, mimeType) {
    const byteCharacters = atob(base64);
    const byteNumbers = new Array(byteCharacters.length);
    for (let i = 0; i < byteCharacters.length; i++) {
        byteNumbers[i] = byteCharacters.charCodeAt(i);
    }
    const byteArray = new Uint8Array(byteNumbers);
    return new Blob([byteArray], { type: mimeType });
}

// Show loading overlay
function showLoading(show) {
    loadingOverlay.style.display = show ? 'flex' : 'none';
}

// Show notification
function showNotification(message, type = 'info') {
    // Create notification element
    const notification = document.createElement('div');
    notification.className = `notification notification-${type}`;
    notification.textContent = message;
    
    // Add styles
    notification.style.cssText = `
        position: fixed;
        top: 2rem;
        right: 2rem;
        padding: 1rem 1.5rem;
        background: ${type === 'success' ? 'var(--success)' : type === 'error' ? 'var(--error)' : 'var(--primary-color)'};
        color: white;
        border-radius: var(--radius);
        box-shadow: var(--shadow-lg);
        z-index: 2000;
        animation: slideIn 0.3s ease;
        max-width: 400px;
    `;
    
    document.body.appendChild(notification);
    
    // Remove after 3 seconds
    setTimeout(() => {
        notification.style.animation = 'slideOut 0.3s ease';
        setTimeout(() => notification.remove(), 300);
    }, 3000);
}


// Add conversation to history
function addToHistory(question, answer) {
    conversationHistory.push({ question, answer, timestamp: new Date() });
    
    // Update display
    if (conversationHistory.length === 1) {
        conversationHistoryDiv.innerHTML = '';
    }
    
    const item = document.createElement('div');
    item.style.cssText = `
        padding: 1rem;
        margin-bottom: 1rem;
        background: var(--background);
        border-radius: var(--radius);
        border-left: 3px solid var(--primary-color);
    `;
    
    item.innerHTML = `
        <div style="color: var(--text-secondary); font-size: 0.875rem; margin-bottom: 0.5rem;">
            ${new Date().toLocaleTimeString()}
        </div>
        <div style="color: var(--primary-color); font-weight: 500; margin-bottom: 0.5rem;">
            Q: ${escapeHtml(question)}
        </div>
        <div style="color: var(--text-primary);">
            A: ${escapeHtml(answer)}
        </div>
    `;
    
    conversationHistoryDiv.appendChild(item);
    conversationHistoryDiv.scrollTop = conversationHistoryDiv.scrollHeight;
}

// Escape HTML to prevent XSS
function escapeHtml(text) {
    const div = document.createElement('div');
    div.textContent = text;
    return div.innerHTML;
}

// Add notification animations
const style = document.createElement('style');
style.textContent = `
    @keyframes slideIn {
        from {
            transform: translateX(400px);
            opacity: 0;
        }
        to {
            transform: translateX(0);
            opacity: 1;
        }
    }
    
    @keyframes slideOut {
        from {
            transform: translateX(0);
            opacity: 1;
        }
        to {
            transform: translateX(400px);
            opacity: 0;
        }
    }
`;
document.head.appendChild(style);

// ===================================
// 🎤 CONTINUOUS VOICE CALL MODE
// ===================================

window.SpeechRecognition =
  window.SpeechRecognition || window.webkitSpeechRecognition;

let recognition;
let isRecognitionActive = false;
let recognitionRestartTimer = null;

const callBtn = document.getElementById("call-btn");
const endBtn = document.getElementById("end-btn");
const voiceStatus = document.getElementById("voice-status");

if (!window.SpeechRecognition) {
    voiceStatus.innerText = "❌ Speech recognition not supported";
    if (callBtn) callBtn.disabled = true;
} else {
    recognition = new SpeechRecognition();
    recognition.lang = languageSelect.value === "hi" ? "hi-IN" : "en-US";
    recognition.continuous = false;
    recognition.interimResults = false;
    recognition.maxAlternatives = 1;
}

// 🎤 START CALL
if (callBtn) {
    callBtn.addEventListener("click", () => {
        if (conversationActive) return;

        conversationActive = true;
        callBtn.disabled = true;
        endBtn.disabled = false;

        voiceStatus.innerText = "📞 Call started. Listening...";
        startListening();
    });
}

// ❌ END CALL
if (endBtn) {
    endBtn.addEventListener("click", () => {
        console.log("Ending call...");
        conversationActive = false;

        // Stop recognition
        stopListening();

        // Stop any playing audio
        if (qaAudioPlayer) {
            qaAudioPlayer.pause();
            qaAudioPlayer.currentTime = 0;
            // Remove event listeners
            qaAudioPlayer.removeEventListener('ended', handleAudioEnded);
            qaAudioPlayer.removeEventListener('error', handleAudioError);
        }

        assistantSpeaking = false;

        // Clear any pending restart timers
        if (recognitionRestartTimer) {
            clearTimeout(recognitionRestartTimer);
            recognitionRestartTimer = null;
        }

        callBtn.disabled = false;
        endBtn.disabled = true;

        voiceStatus.innerText = "❌ Call ended";
        console.log("Call ended successfully");
    });
}

// 🎧 START LISTENING (SAFE WITH RETRY)
function startListening() {
    console.log(`startListening called - conversationActive: ${conversationActive}, isRecognitionActive: ${isRecognitionActive}`);
    
    if (!conversationActive) {
        console.log("Not starting - conversation not active");
        return;
    }
    
    if (isRecognitionActive) {
        console.log("Not starting - recognition already active");
        return;
    }
    
    if (!recognition) {
        console.log("Not starting - recognition not available");
        return;
    }
    
    if (assistantSpeaking) {
        console.log("Not starting - assistant still speaking");
        return;
    }

    // Set flag BEFORE starting to prevent race conditions
    isRecognitionActive = true;
    console.log("Attempting to start recognition...");

    try {
        recognition.start();
        voiceStatus.innerText = "🎧 Listening...";
        console.log("✓ Recognition started successfully");
    } catch (e) {
        console.warn("Recognition start error:", e.message);
        isRecognitionActive = false;
        
        // Retry after delay if conversation is still active
        if (conversationActive) {
            if (e.message && e.message.includes('already')) {
                console.log("Recognition already started, retrying in 500ms...");
                recognitionRestartTimer = setTimeout(() => {
                    isRecognitionActive = false;
                    startListening();
                }, 500);
            } else {
                console.log("Unknown error, retrying in 1000ms...");
                recognitionRestartTimer = setTimeout(() => {
                    startListening();
                }, 1000);
            }
        }
    }
}

// 🛑 STOP LISTENING
function stopListening() {
    if (!isRecognitionActive || !recognition) return;

    try {
        recognition.stop();
    } catch (e) {
        console.warn("Error stopping recognition:", e);
    }

    isRecognitionActive = false;
}

// 🗣 USER SPOKE
if (recognition) {
    recognition.onresult = async (event) => {
        console.log("Recognition result received");
        
        if (!conversationActive) {
            console.log("Ignoring result - conversation not active");
            return;
        }

        // Stop listening immediately
        stopListening();

        const spokenQuestion = event.results[0][0].transcript;
        const confidence = event.results[0][0].confidence;
        
        console.log(`Recognized: "${spokenQuestion}" (confidence: ${confidence.toFixed(2)})`);
        
        if (!spokenQuestion || spokenQuestion.trim().length === 0) {
            console.log("Empty transcription, restarting listening...");
            if (conversationActive) {
                recognitionRestartTimer = setTimeout(startListening, 500);
            }
            return;
        }
        
        voiceStatus.innerText = "🧠 Thinking...";

        await askQuestionByVoice(spokenQuestion);
    };

    // 🔁 MIC CLOSED (DO NOT RESTART HERE)
    recognition.onend = () => {
        console.log("Recognition ended");
        isRecognitionActive = false;
        // Do not restart here - let askQuestionByVoice or error handler manage it
    };

    // ❌ MIC ERROR
    recognition.onerror = (event) => {
        console.error("Mic error:", event.error);
        isRecognitionActive = false;
        
        if (event.error === 'no-speech') {
            console.log("No speech detected");
            voiceStatus.innerText = "🔇 No speech detected, trying again...";
            if (conversationActive && !assistantSpeaking) {
                recognitionRestartTimer = setTimeout(startListening, 1000);
            }
        } else if (event.error === 'aborted') {
            // Normal abort, ignore
            console.log("Recognition aborted normally");
        } else if (event.error === 'not-allowed') {
            console.error("Microphone permission denied");
            voiceStatus.innerText = "❌ Microphone access denied";
            conversationActive = false;
            callBtn.disabled = false;
            endBtn.disabled = true;
        } else {
            console.error("Recognition error:", event.error);
            voiceStatus.innerText = "❌ Mic error: " + event.error;
            if (conversationActive && !assistantSpeaking) {
                recognitionRestartTimer = setTimeout(startListening, 2000);
            }
        }
    };
}

// 🚀 SEND QUESTION → SPEAK → RESTART MIC
async function askQuestionByVoice(question) {
    showLoading(true);

    try {
        const response = await fetch("/api/ask", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
                question,
                language: languageSelect.value,
                speaker_id: parseInt(voiceSelect.value)
            })
        });

        const data = await response.json();

        if (data.success) {
            answerText.textContent = data.answer;
            addToHistory(question, data.answer);

            const audioBlob = base64ToBlob(data.audio, "audio/wav");
            const audioUrl = URL.createObjectURL(audioBlob);
            
            // Remove old event listeners to prevent duplicates
            qaAudioPlayer.removeEventListener('ended', handleAudioEnded);
            qaAudioPlayer.removeEventListener('error', handleAudioError);
            
            // Set new audio
            qaAudioPlayer.src = audioUrl;
            qaAudioPlayer.playbackRate = 1.00;

            assistantSpeaking = true;
            voiceStatus.innerText = "🔊 Speaking...";
            
            // Add event listeners (will be removed before next use)
            qaAudioPlayer.addEventListener('ended', handleAudioEnded);
            qaAudioPlayer.addEventListener('error', handleAudioError);
            
            // Play audio
            try {
                await qaAudioPlayer.play();
                console.log("Audio playing...");
            } catch (playError) {
                console.error("Audio play error:", playError);
                assistantSpeaking = false;
                
                if (conversationActive) {
                    voiceStatus.innerText = "❌ Audio play error, restarting...";
                    recognitionRestartTimer = setTimeout(startListening, 1000);
                }
            }
        } else {
            voiceStatus.innerText = "❌ Failed to get answer";
            showNotification(data.error || 'Failed to get answer', 'error');
            
            // Restart listening after error
            if (conversationActive) {
                recognitionRestartTimer = setTimeout(startListening, 2000);
            }
        }

    } catch (err) {
        console.error("Error in askQuestionByVoice:", err);
        voiceStatus.innerText = "❌ Error processing voice question";
        showNotification('Error processing voice question', 'error');
        
        // Restart listening after error
        if (conversationActive) {
            recognitionRestartTimer = setTimeout(startListening, 2000);
        }
    } finally {
        showLoading(false);
    }
}

// Audio ended handler (separate function to allow removal)
function handleAudioEnded() {
    console.log("Audio playback ended");
    assistantSpeaking = false;

    if (conversationActive) {
        voiceStatus.innerText = "🎧 Listening...";
        console.log("Restarting listening in 800ms...");
        
        // Clear any existing timer
        if (recognitionRestartTimer) {
            clearTimeout(recognitionRestartTimer);
        }
        
        // Wait a bit before restarting to avoid overlapping
        recognitionRestartTimer = setTimeout(() => {
            console.log("Attempting to restart listening...");
            startListening();
        }, 800);
    }
}

// Audio error handler (separate function to allow removal)
function handleAudioError(e) {
    console.error("Audio playback error:", e);
    assistantSpeaking = false;
    
    if (conversationActive) {
        voiceStatus.innerText = "❌ Audio error, restarting...";
        
        // Clear any existing timer
        if (recognitionRestartTimer) {
            clearTimeout(recognitionRestartTimer);
        }
        
        recognitionRestartTimer = setTimeout(() => {
            console.log("Restarting after audio error...");
            startListening();
        }, 1000);
    }
}
