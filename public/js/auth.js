// @ts-check
import {$} from './dom.js';
import {t, tCode} from './i18n.js';
import {useTokens} from './api.js';
import {firebaseConfig, FIREBASE_SDK} from './firebase-config.js';

/** @typedef {{uid: string, name: string, photo: string | null}} Person */
/** @param {any} error */
const reason = error => tCode('auth', String(error?.code ?? 'client').replace(/^auth\//, ''));
/** @param {{onLogin: (person: Person) => void, onLogout: () => void}} handlers */
export function startFirebase({onLogin, onLogout}) {
  /** @type {any} */ let sdk = null;
  /** @type {any} */ let auth = null;
  const ready = (async () => {
    const [app, module] = await Promise.all([import(/* @vite-ignore */ `${FIREBASE_SDK}/firebase-app.js`), import(/* @vite-ignore */ `${FIREBASE_SDK}/firebase-auth.js`)]);
    sdk = module;
    auth = sdk.getAuth(app.initializeApp(firebaseConfig));
    useTokens(async force => auth.currentUser ? auth.currentUser.getIdToken(force === true) : null);
    sdk.onAuthStateChanged(auth, (/** @type {any} */ user) => {
      if (user) onLogin({uid: user.uid, name: user.displayName || user.email || 'User', photo: typeof user.photoURL === 'string' && user.photoURL.startsWith('https://') ? user.photoURL : null});
      else onLogout();
    });
    sdk.getRedirectResult(auth).catch((/** @type {any} */ e) => { $('googleError').textContent = reason(e); });
  })();
  ready.catch(() => { onLogout(); $('googleError').textContent = t('auth.unavailable'); });
  const loaded = async () => { try { await ready; } catch { throw {code: 'unavailable'}; } };

  for (const tab of document.querySelectorAll('[data-auth-tab]')) tab.addEventListener('click', () => {
    const name = /** @type {HTMLElement} */ (tab).dataset.authTab;
    for (const x of document.querySelectorAll('[data-auth-tab]')) x.classList.toggle('active', x === tab);
    for (const p of ['google', 'email']) $('panel-' + p).classList.toggle('active', p === name);
  });
  for (const link of document.querySelectorAll('[data-auth-view]')) link.addEventListener('click', () => {
    const view = /** @type {HTMLElement} */ (link).dataset.authView;
    for (const v of ['register', 'login', 'reset']) $(v + 'Form').hidden = v !== view;
    $(view + 'Form').elements.email.focus();
  });
  $('googleBtn').addEventListener('click', async () => {
    const out = $('googleError'), button = $('googleBtn');
    out.className = 'auth-error';
    out.textContent = '';
    button.disabled = true;
    try {
      await loaded();
      const provider = new sdk.GoogleAuthProvider();
      provider.setCustomParameters({prompt: 'select_account'});
      try { await sdk.signInWithPopup(auth, provider); } catch (/** @type {any} */ e) {
        if (['auth/popup-closed-by-user', 'auth/cancelled-popup-request'].includes(e?.code)) return;
        if (!['auth/popup-blocked', 'auth/internal-error', 'auth/operation-not-supported-in-this-environment'].includes(e?.code)) throw e;
        out.classList.add('auth-ok');
        out.textContent = t('redirecting');
        await sdk.signInWithRedirect(auth, provider);
      }
    } catch (e) { out.className = 'auth-error'; out.textContent = reason(e); } finally { button.disabled = false; }
  });
  /** @param {string} id @param {boolean} needsPassword @param {(email: string, password: string) => Promise<unknown>} work */
  const form = (id, needsPassword, work) => $(id).addEventListener('submit', async (/** @type {SubmitEvent} */ event) => {
    event.preventDefault();
    const f = $(id), out = f.querySelector('.auth-error'), button = f.querySelector('[type=submit]');
    const email = f.elements.email.value.trim(), password = f.elements.password?.value ?? '';
    out.className = 'auth-error';
    out.textContent = !email ? t('emailNeeded') : needsPassword && password.length < 6 ? t('passNeeded') : '';
    if (out.textContent) return;
    button.disabled = true;
    try {
      await loaded();
      await work(email, password);
      if (!needsPassword) { out.classList.add('auth-ok'); out.textContent = t('resetSent'); }
      else f.reset();
    } catch (e) { out.textContent = reason(e); } finally { button.disabled = false; }
  });
  form('registerForm', true, (email, password) => sdk.createUserWithEmailAndPassword(auth, email, password));
  form('loginForm', true, (email, password) => sdk.signInWithEmailAndPassword(auth, email, password));
  form('resetForm', false, async email => {
    // Same answer whether or not the address has an account.
    try { await sdk.sendPasswordResetEmail(auth, email); } catch (/** @type {any} */ e) { if (e?.code !== 'auth/user-not-found') throw e; }
  });
  return {logout: async () => { await loaded(); await sdk.signOut(auth); }};
}
