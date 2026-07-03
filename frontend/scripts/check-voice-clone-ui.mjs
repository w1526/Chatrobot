import assert from 'node:assert/strict';
import { readFileSync, existsSync } from 'node:fs';
import { join } from 'node:path';

const root = new URL('..', import.meta.url).pathname;
const src = (...parts) => join(root, 'src', ...parts);

const componentPath = src('components', 'VoiceCloneControls.tsx');
assert.equal(existsSync(componentPath), true, 'VoiceCloneControls component should exist');

const component = readFileSync(componentPath, 'utf8');
assert.match(component, /语音克隆/, 'component should show the voice clone button/title');
assert.match(component, /朗读克隆文本/, 'component should label the reading script');
assert.match(component, /上传参考音频/, 'component should expose reference audio upload');
assert.match(component, /恢复默认音色/, 'component should expose reset action');
assert.match(component, /VOICE_CLONE_REFERENCE_TEXT/, 'component should use the shared 20-second reference text');

const api = readFileSync(src('services', 'api.ts'), 'utf8');
assert.match(api, /uploadVoiceReference/, 'api service should upload voice references');
assert.match(api, /getVoiceStatus/, 'api service should fetch voice clone status');
assert.match(api, /resetVoiceReference/, 'api service should reset voice clone status');
assert.match(api, /\/api\/tts\/voice\/upload/, 'api service should call voice upload endpoint');
assert.match(api, /\/api\/tts\/voice\/status/, 'api service should call voice status endpoint');
assert.match(api, /\/api\/tts\/voice\/reset/, 'api service should call voice reset endpoint');

const hook = readFileSync(src('hooks', 'useChatRobot.ts'), 'utf8');
assert.match(hook, /uploadVoiceCloneReference/, 'chat hook should expose a voice clone upload action');
assert.match(hook, /refreshVoiceStatus/, 'chat hook should refresh voice clone status');
assert.match(hook, /resetVoiceCloneReference/, 'chat hook should expose a voice clone reset action');

const page = readFileSync(src('pages', 'ChatPage.tsx'), 'utf8');
assert.doesNotMatch(page, /VoiceCloneControls/, 'ChatPage should not render legacy session voice clone controls');
assert.match(page, /克隆家属语音/, 'ChatPage should keep persona voice clone upload available');
assert.match(page, /id="persona-voice-upload"/, 'persona voice upload input should have a stable id');
assert.match(page, /htmlFor="persona-voice-upload"/, 'persona voice clone control should use a label tied to the file input');
assert.doesNotMatch(page, /voiceUploadRef\.current\?\.click\(\)/, 'persona voice clone should not rely on programmatic clicks on a hidden file input');

console.log('voice clone UI checks passed');
