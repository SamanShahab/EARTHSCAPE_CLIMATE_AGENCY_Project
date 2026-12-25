// ============================================================
// PREMIUM CLIMATE INTELLIGENCE LOADER
// ============================================================

// Hide loader when DOM is ready and page assets loaded
function hideLoaderWhenReady() {
    const loader = document.getElementById('es-loader');
    if (!loader) return;

    // Trigger loader fade out
    const hideLoader = () => {
        if (loader && !loader.classList.contains('esl-hide')) {
            loader.classList.add('esl-hide');
        }
    };

    // Hide loader after a minimum time and when page is ready
    // This ensures smooth transition and visual completeness
    if (document.readyState === 'loading') {
        document.addEventListener('DOMContentLoaded', () => {
            setTimeout(hideLoader, 1200); // Allow animations to complete
        });
    } else {
        setTimeout(hideLoader, 1200);
    }

    // Fallback: ensure loader is hidden after max time
    setTimeout(hideLoader, 3500);
}

// Initialize loader hide on script load
hideLoaderWhenReady();

// ============================================================
// PAGE INITIALIZATION
// ============================================================

document.addEventListener('DOMContentLoaded', () => {
    document.body.classList.add('es-page-ready');

    // Keep route changes calm without interfering with forms, downloads, or external links.
    document.addEventListener('click', (event) => {
        const link = event.target.closest('a');
        if (!link || event.defaultPrevented || link.target === '_blank' || link.hasAttribute('download')) return;
        const url = new URL(link.href, window.location.href);
        if (url.origin !== window.location.origin || url.pathname === window.location.pathname && url.hash) return;
        if (url.pathname === window.location.pathname && url.search === window.location.search) return;
        event.preventDefault();
        document.body.classList.add('es-page-leaving');
        window.setTimeout(() => { window.location.href = url.href; }, 180);
    });

    setTimeout(() => {
        document.querySelectorAll('.alert.alert-dismissible').forEach(el => {
            if (window.bootstrap && bootstrap.Alert) {
                const bsAlert = bootstrap.Alert.getOrCreateInstance(el);
                bsAlert.close();
            }
        });
    }, 5000);

    const path = window.location.pathname;
    document.querySelectorAll('.nav-link').forEach(link => {
        const href = link.getAttribute('href');
        if (href && href !== '#' && path.endsWith(href)) {
            link.classList.add('active');
        }
    });

    const revealItems = document.querySelectorAll('.reveal-on-scroll');
    if ('IntersectionObserver' in window) {
        const observer = new IntersectionObserver((entries) => {
            entries.forEach(entry => {
                if (entry.isIntersecting) {
                    entry.target.classList.add('visible');
                    observer.unobserve(entry.target);
                }
            });
        }, { threshold: 0.18 });

        revealItems.forEach(item => observer.observe(item));
    } else {
        revealItems.forEach(item => item.classList.add('visible'));
    }
});
