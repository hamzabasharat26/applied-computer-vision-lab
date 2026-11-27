document.addEventListener('DOMContentLoaded', () => {
    // --- ELEMENT SELECTORS ---
    const form = document.getElementById('image-form');
    const generateBtn = document.getElementById('generate-btn');
    const loader = document.getElementById('image-loader');
    const placeholder = document.getElementById('image-placeholder');
    const generatedImage = document.getElementById('generated-image');
    const gallery = document.getElementById('history-gallery');
    const clearHistoryBtn = document.getElementById('clear-history-btn');
    const modal = document.getElementById('fullscreen-modal');
    const modalImage = document.getElementById('fullscreen-image');
    const closeModalBtn = document.querySelector('.close-modal-btn');
    
    const inputs = {
        prompt: document.getElementById('image-prompt'),
        negative_prompt: document.getElementById('negative-prompt'),
        width: document.getElementById('width'),
        height: document.getElementById('height'),
        steps: document.getElementById('steps'),
        guidance: document.getElementById('guidance'),
        seed: document.getElementById('seed')
    };

    let history = JSON.parse(localStorage.getItem('generationHistory')) || [];

    // --- HELPER FUNCTIONS ---
    const updateSliderValue = (slider, displayId) => {
        document.getElementById(displayId).textContent = slider.value;
    };

    const blobToBase64 = blob => new Promise((resolve, reject) => {
        const reader = new FileReader();
        reader.onloadend = () => resolve(reader.result);
        reader.onerror = reject;
        reader.readAsDataURL(blob);
    });

    const setUIState = (isLoading) => {
        generateBtn.disabled = isLoading;
        if (isLoading) {
            generateBtn.innerHTML = '<i class="fas fa-spinner fa-spin"></i> Generating...';
            loader.style.display = 'block';
            placeholder.style.display = 'none';
            generatedImage.style.display = 'none';
        } else {
            generateBtn.innerHTML = '<i class="fas fa-paint-brush"></i> Generate';
            loader.style.display = 'none';
        }
    };

    // --- HISTORY & GALLERY ---
    const renderGallery = () => {
        gallery.innerHTML = '';
        history.forEach((item, index) => {
            const historyItem = document.createElement('div');
            historyItem.className = 'history-item';
            historyItem.dataset.index = index;
            historyItem.innerHTML = `<img src="${item.imageData}" alt="Generated image">`;
            gallery.appendChild(historyItem);
        });
    };

    const addToHistory = async (blob, settings) => {
        const imageData = await blobToBase64(blob);
        history.unshift({ imageData, settings });
        if (history.length > 50) history.pop();
        localStorage.setItem('generationHistory', JSON.stringify(history));
        renderGallery();
    };

    // --- EVENT HANDLERS ---
    Object.entries(inputs).forEach(([key, element]) => {
        if (element.type === 'range') {
            element.addEventListener('input', () => updateSliderValue(element, `${key}-value`));
        }
    });

    document.getElementById('random-seed-btn').addEventListener('click', () => {
        inputs.seed.value = -1;
    });

    form.addEventListener('submit', async (e) => {
        e.preventDefault();
        const seedValue = parseInt(inputs.seed.value, 10);
        const currentSeed = isNaN(seedValue) || seedValue <= 0 ? Math.floor(Math.random() * 1000000000) : seedValue;

        const settings = {
            prompt: inputs.prompt.value,
            negative_prompt: inputs.negative_prompt.value,
            width: inputs.width.value,
            height: inputs.height.value,
            steps: inputs.steps.value,
            guidance_scale: inputs.guidance.value,
            seed: currentSeed
        };

        setUIState(true);

        try {
            const response = await fetch('/generate-image', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify(settings)
            });

            if (!response.ok) {
                const errorData = await response.json();
                throw new Error(errorData.error || 'Generation failed.');
            }

            const imageBlob = await response.blob();
            const imageUrl = URL.createObjectURL(imageBlob);
            
            generatedImage.src = imageUrl;
            generatedImage.style.display = 'block';
            await addToHistory(imageBlob, settings);

        } catch (error) {
            console.error('Generation Error:', error);
            placeholder.style.display = 'flex';
            placeholder.innerHTML = `<p style="color: #ef4444;">Error: ${error.message}</p>`;
        } finally {
            setUIState(false);
        }
    });

    gallery.addEventListener('click', e => {
        const item = e.target.closest('.history-item');
        if (!item) return;
        
        const historyData = history[item.dataset.index];
        const s = historyData.settings;
        
        generatedImage.src = historyData.imageData;
        generatedImage.style.display = 'block';
        placeholder.style.display = 'none';
        
        Object.keys(inputs).forEach(key => {
            if (s[key] !== undefined) {
                inputs[key].value = s[key];
                if (inputs[key].type === 'range') {
                    updateSliderValue(inputs[key], `${key}-value`);
                }
            }
        });
    });

    clearHistoryBtn.addEventListener('click', () => {
        if (confirm('Clear all generation history?')) {
            history = [];
            localStorage.removeItem('generationHistory');
            renderGallery();
        }
    });

    // Fullscreen Modal Logic
    generatedImage.addEventListener('click', () => {
        if (generatedImage.src) {
            modalImage.src = generatedImage.src;
            modal.style.display = 'flex';
        }
    });
    closeModalBtn.addEventListener('click', () => modal.style.display = 'none');
    modal.addEventListener('click', (e) => {
        if (e.target === modal) modal.style.display = 'none';
    });

    // --- INITIALIZATION ---
    renderGallery();
});