/// <reference types="vite/client" />
import type {
  ClonePreview,
  ClonedVoice,
  DiarizationEvaluation,
  GeneratedScript,
  ModelContainerStatus,
  RecordingSummary,
  RecordingSurface,
  ModelMetadata,
  ScriptRequest,
  TranscriptReference,
  TranscriptRun,
  TranscriptionMode,
  TranscriptSource,
  TranscriptTransport,
  TtsDelivery,
  TtsRun,
  UploadAck,
  AuthUser,
} from "../types/diarization";
import { normalizeModelRun, type DiarizationAdapter } from "./DiarizationAdapter";

/**
 * Adapter for the platform's own backend API (apps/backend_api). The wire
 * format is already the unified contract, so adaptation is re-validation —
 * the same seam every source goes through, keeping the UI honest even if the
 * backend drifts.
 */
export const API_BASE_URL: string = import.meta.env.VITE_API_BASE_URL ?? "/api";

export type BackendEvaluationPayload = DiarizationEvaluation;

export const BackendApiAdapter: DiarizationAdapter<BackendEvaluationPayload> = {
  source: "backend-api",
  adapt(raw) {
    return {
      audioFileId: raw.audioFileId,
      durationSec: raw.durationSec,
      uploadMs: raw.uploadMs,
      models: raw.models.map((model) => normalizeModelRun(model)),
    };
  },
};

/** Fired whenever the API answers 401, so the login gate can take over from
 * wherever the session ran out, instead of each caller showing its own error. */
export const AUTH_EXPIRED_EVENT = "speechdyn:auth-expired";

/** `fetch` for this API: sends the session cookie (the API may sit on another
 * port in dev) and announces a 401. Every API call goes through here. */
export async function apiFetch(input: string, init: RequestInit = {}): Promise<Response> {
  const response = await fetch(input, { credentials: "include", ...init });
  if (response.status === 401) window.dispatchEvent(new Event(AUTH_EXPIRED_EVENT));
  return response;
}

/** The signed-in account, or null when there is no valid session. */
export async function fetchCurrentUser(): Promise<AuthUser | null> {
  const response = await fetch(`${API_BASE_URL}/auth/me`, { credentials: "include" });
  if (response.status === 401) return null;
  if (!response.ok) throw new Error(await errorDetail(response));
  return response.json();
}

export async function signIn(email: string, password: string): Promise<AuthUser> {
  const response = await fetch(`${API_BASE_URL}/auth/login`, {
    method: "POST",
    credentials: "include",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ email, password }),
  });
  if (!response.ok) throw new Error(await errorDetail(response));
  return (await response.json()).user;
}

export async function signOut(): Promise<void> {
  await fetch(`${API_BASE_URL}/auth/logout`, { method: "POST", credentials: "include" });
  window.dispatchEvent(new Event(AUTH_EXPIRED_EVENT));
}

async function errorDetail(response: Response): Promise<string> {
  const parsed = await response.json().catch(() => null);
  if (parsed && typeof parsed === "object" && "detail" in parsed) {
    const detail = (parsed as { detail: unknown }).detail;
    // FastAPI validation errors (422) return `detail` as an array of objects,
    // not a string — stringify it so callers never surface "[object Object]".
    if (detail != null) return typeof detail === "string" ? detail : JSON.stringify(detail);
  }
  return `Request failed with status ${response.status}`;
}

/** One transcription mode's engine name and whether it is usable on this host. */
export interface ModeAvailability {
  asrName: string;
  /** False when this mode's engine has no credentials/endpoint on this host. */
  configured: boolean;
}

/**
 * Runtime settings the frontend can pick up without a rebuild (see backend
 * `GET /config`).
 *
 * `transcriptionModes` describes each mode's engine and availability so the
 * Live Speech toggle can offer both and disable an unconfigured side. It says
 * nothing about what produced an existing transcript — a transcript records its
 * own engine, and none of this may relabel it. `defaultTranscriptionMode` only
 * seeds the toggle's initial position.
 */
/** One engine in the transcript comparison, as the host reports it.
 *
 * `transport` is not decoration: a streaming engine and a chunked one are not
 * measuring the same thing, so every figure rendered for an engine has to be
 * labelled with it. */
export interface TranscriptEngineInfo {
  asrId: string;
  name: string;
  mode: TranscriptionMode;
  // The contract's type, not a copy of its members: this was an inline
  // "stream" | "chunks" and adding "file" to the contract left it silently
  // narrower, so the engine that needed the new label was the one the compiler
  // said could not have it.
  /** The transport this engine's DEFAULT mode produces. Not a constant per
   * engine: cohere-transcribe is chunks live and file in batch. */
  transport: TranscriptTransport;
  /** Default feed mode. Deliberately TranscriptSource and not a parallel type:
   * the mode a session runs an engine in IS the `source` its row ends up with. */
  feedMode: TranscriptSource;
  /** The transport each mode produces. Two fields, not one: the transport is a
   * function of the mode, so the label has to change when the operator flips the
   * control. cohere-transcribe is chunks live and file in batch; inception-stt is
   * chunks either way. */
  liveTransport: TranscriptTransport;
  batchTransport: TranscriptTransport;
  /** Feed modes this engine offers, in menu order; entry 0 is the default. One
   * entry means there is no choice and the UI shows no control. */
  feedModes: TranscriptSource[];
  configured: boolean;
}

/** Everything the transcript surface would otherwise hardcode. All of it comes
 * from .env via GET /config, so none of these are literals in the frontend. */
export interface TranscriptConfig {
  engines: TranscriptEngineInfo[];
  recordSampleRate: number;
  /** Samples per microphone callback. Smaller means PCM reaches a streaming
   * engine sooner; the waveform's render rate is independent of it. */
  recordBlockSamples: number;
  chunkIntervalSec: number;
  /** The BATCH path's cut size — a different setting from chunkIntervalSec, equal
   * to it only by default. A panel in batch mode must label this one. */
  batchSegmentSec: number;
  chunkIntervalMinSec: number;
  chunkIntervalMaxSec: number;
  /** Deadline for a streaming engine's socket to open. A dropped upgrade neither
   * opens nor errors, so without this the recorder would wait forever. */
  socketOpenTimeoutSec: number;
  scriptLengthsMin: number[];
  scriptLanguageMixes: string[];
  scriptHardCases: string[];
  /** Null when no script gateway is configured: the UI then offers only the
   * paste-a-reference path, instead of a Generate button that cannot work. */
  scriptModel: string | null;
}

/** One TTS engine in the comparison, as the host reports it.
 *
 * `delivery` is not decoration, same reasoning as `TranscriptEngineInfo.transport`:
 * a single-shot response and a streamed body do not measure "time to first audio"
 * the same way, so every figure rendered for an engine is labelled with it. */
export interface TtsEngineInfo {
  ttsId: string;
  name: string;
  delivery: TtsDelivery;
  configured: boolean;
  voices: string[];
  defaultVoice: string;
  /** The subset of `voices` added in the latest vendor drop, badged NEW in the
   * picker. Always a subset of `voices`, and sourced from the same setting, so
   * the badge can never name a voice the dropdown does not offer. */
  newVoices?: string[];
  /** Engine-level synthesis settings, true of EVERY voice this engine offers.
   * Neither gateway has a list-voices endpoint, so there is no per-voice
   * metadata anywhere; this must never be rendered as a property of one voice. */
  synthesisParams: Record<string, string>;
}

/** Everything the TTS comparison surface would otherwise hardcode, from .env via
 * GET /config. */
export interface TtsConfig {
  engines: TtsEngineInfo[];
  maxInputChars: number;
}

/** The Clone sub-mode's settings, from .env via GET /config.
 *
 * `uploadsReachable` is the one that changes what the UI offers: the pod
 * downloads the reference clip itself and cannot reach this API unless a host
 * declares a base URL it can resolve. False means only an already-public clip
 * URL can be cloned from, and the UI says so rather than showing a file picker
 * whose every use would fail. */
export interface VoiceCloneConfig {
  configured: boolean;
  /** Exactly what .env holds — the pod has no list-dialects route. */
  dialects: string[];
  defaultDialect: string;
  maxPromptChars: number;
  uploadsReachable: boolean;
  /** The engine a cloned voice becomes usable through. */
  previewTtsId: string;
}

export interface RuntimeConfig {
  pollIntervalMs: number;
  defaultTranscriptionMode: TranscriptionMode;
  transcriptionModes: Record<TranscriptionMode, ModeAvailability>;
  transcript: TranscriptConfig;
  tts?: TtsConfig;
  voiceClone?: VoiceCloneConfig;
}

export async function fetchRuntimeConfig(): Promise<RuntimeConfig> {
  const response = await apiFetch(`${API_BASE_URL}/config`);
  if (!response.ok) throw new Error(await errorDetail(response));
  return response.json();
}

/** The honest model registry: real engines, real availability — no fabricated capability. */
export async function fetchModelCatalog(): Promise<ModelMetadata[]> {
  const response = await apiFetch(`${API_BASE_URL}/models`);
  if (!response.ok) throw new Error(await errorDetail(response));
  return response.json();
}

/**
 * Real-time GPU-residency lifecycle state for every supervisor-managed
 * model, platform-wide (not scoped to one evaluation). Polled continuously
 * by App.tsx on its own loop — unlike the evaluation poll, this doesn't
 * stop just because the currently-loaded evaluation has no in-flight
 * models, since a model's residency can change from a different
 * evaluation's job entirely.
 */
export async function fetchModelStatus(): Promise<ModelContainerStatus[]> {
  const response = await apiFetch(`${API_BASE_URL}/models/status`);
  if (!response.ok) throw new Error(await errorDetail(response));
  return response.json();
}

/**
 * Upload audio and get an immediate ack (queued models); `onProgress`
 * reports real bytes-sent progress from the browser's own upload transfer —
 * never a simulated percentage.
 */
export function uploadAudio(file: File, modelIds: string[], onProgress?: (pct: number) => void): Promise<UploadAck> {
  return new Promise((resolve, reject) => {
    const form = new FormData();
    form.append("file", file);
    const xhr = new XMLHttpRequest();
    xhr.open("POST", `${API_BASE_URL}/upload?models=${encodeURIComponent(modelIds.join(","))}`);
    xhr.withCredentials = true;
    xhr.upload.onprogress = (event) => {
      if (event.lengthComputable && onProgress) onProgress((event.loaded / event.total) * 100);
    };
    xhr.onload = () => {
      if (xhr.status === 401) window.dispatchEvent(new Event(AUTH_EXPIRED_EVENT));
      if (xhr.status >= 200 && xhr.status < 300) {
        resolve(JSON.parse(xhr.responseText) as UploadAck);
        return;
      }
      const detail = (() => {
        try {
          return JSON.parse(xhr.responseText)?.detail;
        } catch {
          return null;
        }
      })();
      reject(new Error(detail ?? `Upload failed with status ${xhr.status}`));
    };
    xhr.onerror = () => reject(new Error("Upload failed: network error"));
    xhr.send(form);
  });
}

/**
 * Pull a recording from an external stream URL (production ADEO or the local
 * replica) instead of a browser file. The backend does the fetch, so there's
 * no client-side byte progress. `token`, when set, was parsed from a pasted
 * curl and overrides the backend's RECORDING_API_TOKEN.
 */
export async function ingestRecording(url: string, token: string | undefined, modelIds: string[]): Promise<UploadAck> {
  const response = await apiFetch(`${API_BASE_URL}/upload/blob`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ url, token, models: modelIds.join(",") }),
  });
  if (!response.ok) throw new Error(await errorDetail(response));
  return response.json();
}

/**
 * Accept either a bare stream URL or a full `curl` command pasted from Postman.
 * Pulls out the first http(s) token as the URL and a `Bearer` token from an
 * `Authorization` header if present. A bare URL yields `{ url }` with no token.
 */
export function parseBlobInput(raw: string): { url: string; token?: string } {
  const trimmed = raw.trim();
  const url = trimmed.match(/https?:\/\/[^\s"']+/)?.[0] ?? "";
  const token = trimmed.match(/[Bb]earer\s+([^\s"']+)/)?.[1];
  return token ? { url, token } : { url };
}

/** Poll target — the real, current state of one evaluation. */
export async function fetchEvaluation(audioFileId: number): Promise<DiarizationEvaluation> {
  const response = await apiFetch(`${API_BASE_URL}/evaluations/${audioFileId}`);
  if (!response.ok) throw new Error(await errorDetail(response));
  return BackendApiAdapter.adapt(await response.json());
}

/** Persist the client-measured upload time once, right after the upload finishes. */
export async function patchUploadTiming(audioFileId: number, uploadMs: number): Promise<DiarizationEvaluation> {
  const response = await apiFetch(`${API_BASE_URL}/evaluations/${audioFileId}`, {
    method: "PATCH",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ uploadMs }),
  });
  if (!response.ok) throw new Error(await errorDetail(response));
  return BackendApiAdapter.adapt(await response.json());
}

/** Requeue one model against the audio already uploaded, leaving the other models' runs alone. */
export async function retryModel(audioFileId: number, modelId: string): Promise<DiarizationEvaluation> {
  const response = await apiFetch(`${API_BASE_URL}/evaluations/${audioFileId}/models/${encodeURIComponent(modelId)}/retry`, {
    method: "POST",
  });
  if (!response.ok) throw new Error(await errorDetail(response));
  return BackendApiAdapter.adapt(await response.json());
}

/** Delete a recording and all its backend evidence (DB rows + stored audio).
 * Idempotent: a 404 means it's already gone, which is success from the caller's
 * point of view (e.g. a stale localStorage card whose row was already removed). */
export async function deleteEvaluation(audioFileId: number): Promise<void> {
  const response = await apiFetch(`${API_BASE_URL}/evaluations/${audioFileId}`, { method: "DELETE" });
  if (response.status === 404) return;
  if (!response.ok) throw new Error(await errorDetail(response));
}

/**
 * Every live-speech transcript for one recording — at most one per ASR engine,
 * so an online and an offline run coexist and the panel can switch between
 * them. Empty when none was ever started: a recording predating the feature, or
 * a host with no ASR engine configured. That is a real state the panel renders
 * as an offer to run one, not an error.
 *
 * Deliberately its own request rather than a field on the evaluation: a long
 * recording's word list is hundreds of KB, and the evaluation is polled every
 * pollIntervalMs while models are in flight.
 */
export async function fetchTranscripts(audioFileId: number): Promise<TranscriptRun[]> {
  const response = await apiFetch(`${API_BASE_URL}/evaluations/${audioFileId}/transcript`);
  if (!response.ok) throw new Error(await errorDetail(response));
  return response.json();
}

/**
 * Run or re-run the transcript for audio already uploaded, in the chosen mode.
 * The backend resolves that mode's engine and keys the row on it, so running
 * the other mode ADDS a transcript rather than replacing the existing one; only
 * re-running the same mode overwrites. Returns just the run it started.
 */
export async function startTranscript(audioFileId: number, mode: TranscriptionMode): Promise<TranscriptRun> {
  const response = await apiFetch(`${API_BASE_URL}/evaluations/${audioFileId}/transcript`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ mode }),
  });
  if (!response.ok) throw new Error(await errorDetail(response));
  return response.json();
}

/** One origin for playback and waveform decoding — the API streams from whichever lane owns the audio. */
/** Every recording on one surface, newest first.
 *
 * One request for the whole list. It replaces a pattern where the page assembled its
 * list from localStorage and then fetched each recording's full evaluation to refresh
 * the counts — N requests to render one page, showing whatever a particular browser
 * happened to remember rather than what exists. */
export async function fetchRecordings(surface: RecordingSurface): Promise<RecordingSummary[]> {
  const response = await apiFetch(`${API_BASE_URL}/recordings?surface=${surface}`);
  if (!response.ok) throw new Error(await errorDetail(response));
  return (await response.json()) as RecordingSummary[];
}

/** Generate a script to read aloud, which becomes the scoring reference. */
export async function generateScript(request: ScriptRequest): Promise<GeneratedScript> {
  const response = await apiFetch(`${API_BASE_URL}/transcript/script`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(request),
  });
  if (!response.ok) throw new Error(await errorDetail(response));
  return (await response.json()) as GeneratedScript;
}

/** What a freshly opened live session reports back about itself. */
export interface LiveSessionAck {
  sessionId: string;
  asrIds: string[];
  chunkIntervalSec: number;
  sampleRate: number;
  /** `transport` is what THIS session will actually use, already resolved from the
   * caller's pick — the browser keys its feeding on it, so it must be the server's
   * answer rather than the browser's request. */
  engines: Array<{
    asrId: string;
    name: string;
    feedMode: TranscriptSource;
    feedModes: TranscriptSource[];
    transport: TranscriptTransport;
  }>;
}

/** Open a live read-aloud session. The transcripts accumulate server-side, next
 * to the calls that produce them — see the backend router for why. */
export async function openLiveSession(
  asrIds: string[],
  chunkIntervalSec: number,
  referenceText: string,
  /** Per-engine feed mode, for engines that offer more than one. Omitted entries
   * take that engine's default. Sent at open and fixed for the run: the operator
   * can move the control mid-recording and what ran must stay what is
   * labelled. */
  modes?: Record<string, TranscriptSource>,
): Promise<LiveSessionAck> {
  const response = await apiFetch(`${API_BASE_URL}/transcript/session`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ asrIds, chunkIntervalSec, referenceText, modes }),
  });
  if (!response.ok) throw new Error(await errorDetail(response));
  return (await response.json()) as LiveSessionAck;
}

/** Send one chunk to a request/response engine. The returned latency is the same
 * value the server records, so the panel and the scorecard cannot disagree. */
export async function sendLiveChunk(
  sessionId: string,
  asrId: string,
  chunkIndex: number,
  wav: Blob,
  signal?: AbortSignal,
): Promise<{ text: string; latencyMs: number; chunkIndex: number }> {
  const form = new FormData();
  form.append("sessionId", sessionId);
  form.append("asrId", asrId);
  form.append("chunkIndex", String(chunkIndex));
  form.append("file", wav, `chunk${chunkIndex}.wav`);
  // `signal` is not optional in practice: a chunk request can outlive the
  // recording by MINUTES (moss-transcribe measured 243s for one 3s chunk), and
  // the browser allows only ~6 connections per origin. Without cancellation
  // those requests hold every connection and the finalize POST that Stop
  // depends on queues behind them, so Stop appears to hang.
  const response = await apiFetch(`${API_BASE_URL}/transcript/chunk`, {
    method: "POST", body: form, signal,
  });
  if (!response.ok) throw new Error(await errorDetail(response));
  return await response.json();
}

/** WebSocket URL for a streaming engine's relay. Derived from API_BASE_URL so it
 * follows the same origin and dev proxy as every other call. */
export function liveStreamUrl(sessionId: string, asrId: string): string {
  const base = API_BASE_URL.startsWith("http")
    ? API_BASE_URL
    : `${window.location.origin}${API_BASE_URL}`;
  return `${base.replace(/^http/, "ws")}/transcript/live/${sessionId}/${encodeURIComponent(asrId)}`;
}

/** Persist a finished session: the recording, its reference, and each engine's
 * captured transcript with its measured timings and scores. Nothing is re-run.
 *
 * `audioFileId` is the row the script was saved to when it was generated; passing it
 * attaches this recording to that entry instead of creating a second one. Omitted for
 * a session started from a pasted reference, which has no row yet. */
export async function finalizeLiveSession(
  sessionId: string,
  recording: Blob,
  referenceText: string,
  referenceSource: "script" | "pasted",
  scriptParams: Record<string, unknown> | null,
  audioFileId: number | null,
): Promise<TranscriptRun[]> {
  const form = new FormData();
  form.append("file", recording, "read-aloud.wav");
  form.append("referenceText", referenceText);
  form.append("referenceSource", referenceSource);
  if (scriptParams) form.append("scriptParams", JSON.stringify(scriptParams));
  if (audioFileId != null) form.append("audioFileId", String(audioFileId));
  const response = await apiFetch(`${API_BASE_URL}/transcript/session/${sessionId}/finalize`, {
    method: "POST",
    body: form,
  });
  if (!response.ok) throw new Error(await errorDetail(response));
  return (await response.json()) as TranscriptRun[];
}

/** The reference a recording is scored against, or null when it has none. */
export async function fetchReference(audioFileId: number): Promise<TranscriptReference | null> {
  const response = await apiFetch(`${API_BASE_URL}/evaluations/${audioFileId}/reference`);
  if (response.status === 404) return null;
  if (!response.ok) throw new Error(await errorDetail(response));
  return (await response.json()) as TranscriptReference;
}

/** Save a script the operator supplied, creating the recording row it needs.
 * `putReference` replaces the text on a row that already exists; this is the
 * one that brings the row into being, so a pasted script can be synthesized. */
export async function createReference(text: string): Promise<TranscriptReference> {
  const response = await apiFetch(`${API_BASE_URL}/transcript/reference`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ text }),
  });
  if (!response.ok) throw new Error(await errorDetail(response));
  return (await response.json()) as TranscriptReference;
}

/** Set the reference for a recording that already exists. Existing scores are
 * cleared by the backend rather than recomputed, so nothing shows a stale WER. */
export async function putReference(
  audioFileId: number,
  text: string,
  source: "script" | "pasted" = "pasted",
): Promise<TranscriptReference> {
  const response = await apiFetch(`${API_BASE_URL}/evaluations/${audioFileId}/reference`, {
    method: "PUT",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ text, source }),
  });
  if (!response.ok) throw new Error(await errorDetail(response));
  return (await response.json()) as TranscriptReference;
}

/** Run several engines over stored audio — one job per engine, all-or-nothing on
 * validation so a typo cannot leave half a comparison running. */
export async function startTranscripts(
  audioFileId: number,
  asrIds: string[],
  /** Per engine, because the mode toggle is per engine. Anything unlisted runs
   *  batch, which is what a stored-audio run has always meant. */
  feedModes?: Record<string, TranscriptSource>,
  /** The interval a "live" replay cuts at — the operator's slider, so the run is
   *  cut at what the panel labels it with. */
  chunkIntervalSec?: number,
): Promise<TranscriptRun[]> {
  const response = await apiFetch(`${API_BASE_URL}/evaluations/${audioFileId}/transcripts`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ asrIds, feedModes, chunkIntervalSec }),
  });
  if (!response.ok) throw new Error(await errorDetail(response));
  return (await response.json()) as TranscriptRun[];
}

export function audioStreamUrl(audioFileId: number): string {
  return `${API_BASE_URL}/evaluations/${audioFileId}/audio`;
}

/** Synthesize this recording's reference text with one TTS engine. One engine per
 * call, always — never both in one request, so a hamsa-tts failure cannot take
 * inception-tts's result down with it. A "failed" run still comes back as a
 * TtsRun (status "failed", error set), never a thrown error for that case. */
export async function synthesizeTts(audioFileId: number, ttsId: string, voice?: string): Promise<TtsRun> {
  const response = await apiFetch(`${API_BASE_URL}/evaluations/${audioFileId}/tts/${encodeURIComponent(ttsId)}`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ voice: voice ?? null }),
  });
  if (!response.ok) throw new Error(await errorDetail(response));
  return (await response.json()) as TtsRun;
}

/** Every TTS engine's synthesis of one recording's reference — at most one per
 * engine. Empty when no engine has synthesized it yet. */
export async function fetchTtsRuns(audioFileId: number): Promise<TtsRun[]> {
  const response = await apiFetch(`${API_BASE_URL}/evaluations/${audioFileId}/tts`);
  if (!response.ok) throw new Error(await errorDetail(response));
  return (await response.json()) as TtsRun[];
}

/** One engine's synthesized clip, Range-capable. `download` adds a
 * Content-Disposition header so this can be used directly as an <a href>. */
/** `version` busts the browser cache after a re-synthesis: the URL is otherwise
 * identical for a clip whose bytes have been replaced, so the player and the
 * waveform would both keep serving the previous take. The server ignores it. */
export function ttsAudioUrl(
  audioFileId: number,
  ttsId: string,
  download?: boolean,
  version?: number,
  voice?: string,
): string {
  const params = new URLSearchParams();
  if (download) params.set("download", "1");
  if (version) params.set("v", String(version));
  // An engine can hold one clip per voice; the route only serves an unnamed
  // one while there is exactly one, so always name it when we know it.
  if (voice) params.set("voice", voice);
  const suffix = params.toString() ? `?${params}` : "";
  return `${API_BASE_URL}/evaluations/${audioFileId}/tts/${encodeURIComponent(ttsId)}/audio${suffix}`;
}


// --- Voice cloning ---------------------------------------------------------
// Three calls, one per thing the pod actually does, rather than one "clone
// this" round trip: extraction is the expensive half and the operator picks a
// name and dialect once they know it succeeded.

/** Every voice this deployment has cloned, newest first.
 *
 * OUR record, not the pod's. The pod holds registrations in memory and exposes
 * no route that lists them, so a voice listed "registered" here may have been
 * dropped by a pod restart — the UI states that rather than implying live
 * state. */
export async function fetchClonedVoices(): Promise<ClonedVoice[]> {
  const response = await apiFetch(`${API_BASE_URL}/voice-clone`);
  if (!response.ok) throw new Error(await errorDetail(response));
  return (await response.json()) as ClonedVoice[];
}

/** Step 1: hand the pod a reference clip URL and its verbatim transcript.
 *
 * A rejected clip comes back as a normal ClonedVoice with status "failed" and
 * the pod's own message in `error`, not as a thrown error — the row is the
 * record of the attempt. */
export async function extractVoiceTokens(
  audioUrl: string,
  promptText: string,
  dialect?: string,
): Promise<ClonedVoice> {
  const response = await apiFetch(`${API_BASE_URL}/voice-clone/extract`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ audioUrl, promptText, dialect: dialect ?? null }),
  });
  if (!response.ok) throw new Error(await errorDetail(response));
  return (await response.json()) as ClonedVoice;
}

/** Step 2: file the extracted tokens under a speaker name. */
export async function registerClonedVoice(
  voiceId: number,
  speakerId: string,
  dialect?: string,
): Promise<ClonedVoice> {
  const response = await apiFetch(`${API_BASE_URL}/voice-clone/${voiceId}/register`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ speakerId, dialect: dialect ?? null }),
  });
  if (!response.ok) throw new Error(await errorDetail(response));
  return (await response.json()) as ClonedVoice;
}

/** Step 3: synthesize with the cloned voice, through the ordinary TTS engine.
 * Nothing scores the result against the reference — no such measurement exists
 * here, so the artifact is A/B playback. */
export async function previewClonedVoice(voiceId: number, text: string): Promise<ClonePreview> {
  const response = await apiFetch(`${API_BASE_URL}/voice-clone/${voiceId}/preview`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ text }),
  });
  if (!response.ok) throw new Error(await errorDetail(response));
  return (await response.json()) as ClonePreview;
}

/** Forget a voice locally. The pod has no delete route, so a registered
 * speaker stays resident there until it restarts. */
export async function deleteClonedVoice(voiceId: number): Promise<void> {
  const response = await apiFetch(`${API_BASE_URL}/voice-clone/${voiceId}`, { method: "DELETE" });
  if (!response.ok) throw new Error(await errorDetail(response));
}

/** Upload a reference clip and get back the URL to clone from. Only usable
 * where `VoiceCloneConfig.uploadsReachable` is true. */
export async function uploadCloneReference(file: File): Promise<{ audioUrl: string; audioSec?: number }> {
  const body = new FormData();
  body.append("file", file);
  const response = await apiFetch(`${API_BASE_URL}/voice-clone/reference`, { method: "POST", body });
  if (!response.ok) throw new Error(await errorDetail(response));
  return (await response.json()) as { audioUrl: string; audioSec?: number };
}

/** The stored preview clip. `version` busts the browser cache after a
 * re-preview replaces the bytes behind an unchanged URL — same reason
 * `ttsAudioUrl` takes one. The server ignores it. */
export function clonePreviewAudioUrl(voiceId: number, download?: boolean, version?: number): string {
  const params = new URLSearchParams();
  if (download) params.set("download", "1");
  if (version) params.set("v", String(version));
  const query = params.toString();
  return `${API_BASE_URL}/voice-clone/${voiceId}/preview/audio${query ? `?${query}` : ""}`;
}
