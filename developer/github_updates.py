"""Authenticated, fail-closed model updates; inference never uses this module."""
import ctypes
from ctypes import wintypes as W
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import threading
import sys
import urllib.request
import urllib.parse
from .paths import LIBRARY

REPO = 'TommyMaHaoKun/Garguantua-Authorized-Offline-Version'
API = 'https://api.github.com/repos/' + REPO
APP_VERSION = '1.1'
TARGET = 'GargantuaAuthorized/GitHub/' + REPO
LOCK = threading.Lock()


class Credential(ctypes.Structure):
    _fields_ = [('Flags', W.DWORD), ('Type', W.DWORD), ('TargetName', W.LPWSTR),
                ('Comment', W.LPWSTR), ('LastWritten', W.FILETIME),
                ('CredentialBlobSize', W.DWORD), ('CredentialBlob', ctypes.POINTER(ctypes.c_ubyte)),
                ('Persist', W.DWORD), ('AttributeCount', W.DWORD), ('Attributes', ctypes.c_void_p),
                ('TargetAlias', W.LPWSTR), ('UserName', W.LPWSTR)]


def credential_api():
    api = ctypes.WinDLL('Advapi32.dll', use_last_error=True)
    api.CredReadW.argtypes = [W.LPCWSTR, W.DWORD, W.DWORD, ctypes.POINTER(ctypes.POINTER(Credential))]
    api.CredReadW.restype = W.BOOL
    api.CredWriteW.argtypes = [ctypes.POINTER(Credential), W.DWORD]
    api.CredWriteW.restype = W.BOOL
    api.CredFree.argtypes = [ctypes.c_void_p]
    api.CredDeleteW.argtypes = [W.LPCWSTR, W.DWORD, W.DWORD]
    return api


def save_token(token):
    if sys.platform == 'darwin':
        from keyring.backends.macOS import Keyring
        store = Keyring()
        if token.strip():
            store.set_password(TARGET, 'GitHub', token.strip())
        elif store.get_password(TARGET, 'GitHub') is not None:
            store.delete_password(TARGET, 'GitHub')
        return
    api = credential_api()
    if not token:
        api.CredDeleteW(TARGET, 1, 0)
        return
    raw = token.strip().encode('utf-8')
    blob = (ctypes.c_ubyte * len(raw)).from_buffer_copy(raw)
    cred = Credential(Type=1, TargetName=TARGET, CredentialBlobSize=len(raw),
                      CredentialBlob=blob, Persist=2, UserName='GitHub')
    if not api.CredWriteW(ctypes.byref(cred), 0):
        raise OSError('Windows credential storage failed')


def get_token():
    if sys.platform == 'darwin':
        from keyring.backends.macOS import Keyring
        return Keyring().get_password(TARGET, 'GitHub')
    api = credential_api(); cred = ctypes.POINTER(Credential)()
    if api.CredReadW(TARGET, 1, 0, ctypes.byref(cred)):
        try:
            return ctypes.string_at(cred.contents.CredentialBlob, cred.contents.CredentialBlobSize).decode('utf-8')
        finally:
            api.CredFree(cred)
    # Reuse the user's own GitHub CLI login. Never log or embed its output.
    try:
        result = subprocess.run(['gh', 'auth', 'token', '--hostname', 'github.com'],
            capture_output=True, text=True, timeout=10,
            creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
        if result.returncode == 0:
            return result.stdout.strip()
    except (OSError, subprocess.TimeoutExpired):
        pass
    return None


class SafeRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        parsed = urllib.parse.urlparse(newurl)
        if parsed.scheme != 'https' or parsed.hostname not in (
            'api.github.com', 'release-assets.githubusercontent.com', 'objects.githubusercontent.com', 'github.com'):
            raise ValueError('Unexpected download redirect')
        redirected = super().redirect_request(req, fp, code, msg, headers, newurl)
        if parsed.hostname != 'api.github.com':
            redirected.remove_header('Authorization')
        return redirected


def request(url, token, binary=False):
    if not url.startswith(API + '/'):
        raise ValueError('Unexpected GitHub endpoint')
    headers = {'Accept': 'application/octet-stream' if binary else 'application/vnd.github+json',
               'Authorization': 'Bearer ' + token, 'User-Agent': 'Gargantua-Authorized-Offline',
               'X-GitHub-Api-Version': '2022-11-28'}
    return urllib.request.build_opener(SafeRedirect()).open(urllib.request.Request(url, headers=headers), timeout=20)


def read_json(url, token, binary=False):
    with request(url, token, binary) as response:
        raw = response.read(2_000_001)
    if len(raw) > 2_000_000:
        raise ValueError('Manifest too large')
    return json.loads(raw)


def validate(manifest, assets):
    if manifest.get('schema') != 1 or not isinstance(manifest.get('models'), list) or not 1 <= len(manifest['models']) <= 1000:
        raise ValueError('Unsupported model catalog')
    ids = set()
    for item in manifest['models']:
        digest = item.get('sha256', '')
        if not re.fullmatch('[a-f0-9]{64}', digest) or item.get('family') not in ('public', 'legacy', 'katagomo'):
            raise ValueError('Invalid model identity')
        if not re.fullmatch('[a-zA-Z0-9_-]{1,100}', item.get('id', '')) or item['id'] in ids:
            raise ValueError('Invalid or duplicate model ID')
        ids.add(item['id'])
        if not isinstance(item.get('name'), str) or len(item['name']) > 200:
            raise ValueError('Invalid model name')
        if not item.get('boards') or any(n not in (9, 13, 15, 19, 20) for n in item['boards']):
            raise ValueError('Invalid board sizes')
        ext = '.bin' if item['family'] == 'katagomo' else '.pt'
        expected = digest + ext
        if item.get('asset') != expected or expected not in assets:
            raise ValueError('Missing content-addressed model asset')
        asset = assets[expected]
        if not isinstance(asset.get('id'), int) or not 0 < asset.get('size', 0) <= 512_000_000:
            raise ValueError('Invalid model asset size')
    if manifest.get('default') not in ids:
        raise ValueError('Missing default model')


def download(asset, target, digest, token):
    temp = target.with_suffix(target.suffix + '.part')
    target.parent.mkdir(parents=True, exist_ok=True)
    try:
        total = 0; hasher = hashlib.sha256()
        with request(API + '/releases/assets/' + str(asset['id']), token, True) as source, temp.open('wb') as out:
            while chunk := source.read(1024 * 1024):
                total += len(chunk)
                if total > asset['size']:
                    raise ValueError('Model download exceeds declared size')
                out.write(chunk); hasher.update(chunk)
            out.flush(); os.fsync(out.fileno())
        if total != asset['size'] or hasher.hexdigest() != digest:
            raise ValueError('Model download failed SHA256 verification')
        temp.replace(target)
    finally:
        temp.unlink(missing_ok=True)


def sync():
    if not LOCK.acquire(blocking=False):
        return '正在检查更新…'
    try:
        token = get_token()
        if not token:
            return '离线可用；点击 GitHub 授权后即可检查私有模型更新。'
        release = read_json(API + '/releases/latest', token)
        assets = {a['name']: a for a in release.get('assets', [])}
        asset = assets.get('models.json')
        if not asset:
            raise ValueError('Release lacks model catalog')
        manifest = read_json(API + '/releases/assets/' + str(int(asset['id'])), token, True)
        validate(manifest, assets)
        current = json.loads((LIBRARY / 'catalog.json').read_text(encoding='utf-8'))
        old = {e['sha256']: e for e in current['models']}
        models = []; count = 0
        for item in manifest['models']:
            entry = {k: item[k] for k in ('id', 'name', 'family', 'boards', 'sha256', 'trained_boards', 'generation') if k in item}
            previous = old.get(item['sha256'])
            path = (LIBRARY / previous['file']).resolve() if previous else LIBRARY / 'downloaded' / item['asset']
            if not path.is_relative_to(LIBRARY.resolve()):
                raise ValueError('Invalid local model path')
            good = False
            if path.is_file():
                with path.open('rb') as handle:
                    good = hashlib.file_digest(handle, 'sha256').hexdigest() == item['sha256']
            if not good:
                # Always use a new immutable path; never overwrite a running model.
                path = LIBRARY / 'downloaded' / item['asset']
                download(assets[item['asset']], path, item['sha256'], token); count += 1
            entry['file'] = path.relative_to(LIBRARY).as_posix(); models.append(entry)
        # Preserve every previous champion even if a later release omits it.
        ids = {e['id'] for e in models}
        models.extend(e for e in current['models'] if e['id'] not in ids)
        for entry in models:
            if entry['family'] == 'katagomo':
                entry['current_new'] = entry['id'] == manifest['default']
        catalog = {'schema': 1, 'default': manifest['default'], 'release': release['tag_name'], 'models': models}
        temporary = LIBRARY / 'catalog.json.tmp'
        temporary.write_text(json.dumps(catalog, ensure_ascii=False, indent=2), encoding='utf-8')
        temporary.replace(LIBRARY / 'catalog.json')
        suffix = '；开发版有新版，请从仓库 Releases 下载。' if manifest.get('app_version', APP_VERSION) != APP_VERSION else ''
        return (f'已更新 {count} 个模型；当前对局保持原模型。' if count else '模型库已是最新；全部推理在本机运行。') + suffix
    except Exception:
        # Do not surface signed URLs, token-bearing headers or response bodies.
        return '更新未完成；继续使用本地模型。请检查网络及 GitHub 仓库授权。'
    finally:
        LOCK.release()


def configure_account():
    from tkinter import Tk, simpledialog
    root = Tk(); root.withdraw(); root.attributes('-topmost', True)
    try:
        token = simpledialog.askstring('GitHub 私有仓库授权',
            '输入仅对此仓库拥有 Contents: Read 权限的令牌。\n需要先成为仓库协作者。\n保存在系统凭据存储（Mac 钥匙串），不写入模型或配置。\n留空并确定可清除已保存授权。',
            show='*', parent=root)
        if token is not None:
            save_token(token)
        return token is not None
    finally:
        root.destroy()
