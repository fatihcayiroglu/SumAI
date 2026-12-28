// Browser tests drive the real page and the real HTTP server; only the AI providers (and in
// account mode the Firebase SDK) are fakes.
import {chromium} from 'playwright';
import {token} from './server.mjs';

const FIREBASE_APP = 'export const initializeApp = c => c;';
/** A stand-in for the Firebase SDK that signs in as whichever user the email names. */
const FIREBASE_AUTH = `
let listener = () => {}, auth = {currentUser: null};
const user = async email => ({uid: email.split('@')[0], displayName: email.split('@')[0], email, photoURL: null, getIdToken: async () => window.__token(email.split('@')[0])});
export const getAuth = () => auth;
export const onAuthStateChanged = (a, f) => { listener = f; setTimeout(() => f(auth.currentUser), 0); };
export const getRedirectResult = async () => null;
export class GoogleAuthProvider { setCustomParameters() {} }
export const signInWithPopup = async () => { throw {code: 'auth/popup-closed-by-user'}; };
export const signInWithRedirect = async () => {};
export const signInWithEmailAndPassword = async (a, email, password) => { if (password === 'yanlis-sifre') throw {code: 'auth/wrong-password'}; auth.currentUser = await user(email); listener(auth.currentUser); };
export const createUserWithEmailAndPassword = signInWithEmailAndPassword;
export const sendPasswordResetEmail = async () => {};
export const signOut = async () => { auth.currentUser = null; listener(null); };
`;
export async function openBrowser() {
  const browser = await chromium.launch();
  return {browser, close: () => browser.close(), async page(base, options = {}) {
    const context = await browser.newContext({viewport: {width: 1280, height: 800}, locale: 'tr-TR', ...options}), page = await context.newPage();
    const problems = [];
    page.on('console', m => { if (['error', 'warning'].includes(m.type())) problems.push(m.text()); });
    page.on('pageerror', e => problems.push(String(e)));
    await context.exposeFunction('__token', uid => token(uid));
    await context.route(url => !String(url).startsWith(base) && !String(url).startsWith('data:'), route => {
      const url = route.request().url();
      if (url.endsWith('/firebase-app.js')) return route.fulfill({contentType: 'text/javascript', headers: {'Access-Control-Allow-Origin': '*'}, body: FIREBASE_APP});
      if (url.endsWith('/firebase-auth.js')) return route.fulfill({contentType: 'text/javascript', headers: {'Access-Control-Allow-Origin': '*'}, body: FIREBASE_AUTH});
      if (url.includes('fonts.googleapis.com')) return route.fulfill({contentType: 'text/css', body: ''});
      return route.abort();
    });
    await page.goto(base);
    return {page, context, problems};
  }};
}
/** Accepts the consent dialog and remembers it. */
export async function allowCloud(page) {
  await page.locator('#consentRemember').check();
  await page.locator('dialog [data-action=allow]').click();
}
export async function ask(page, text) {
  await page.locator('#userInput').fill(text);
  await page.locator('#sendBtn').click();
}
