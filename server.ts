import 'dotenv/config';
import express from 'express';
import http from 'http';
import path from 'path';
import { fileURLToPath } from 'url';
import { WebSocketServer, WebSocket } from 'ws';
import {
  GoogleGenAI,
  Modality,
  Type,
  type FunctionDeclaration,
  type LiveServerMessage,
  type Session,
} from '@google/genai';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

const PORT = 3000;
const ALLOWED_VOICES = new Set(['Kore', 'Zephyr', 'Puck', 'Charon', 'Fenrir']);
const ALLOWED_SECTIONS = new Set(['top', 'services', 'location', 'reviews', 'consultation']);
const ALLOWED_SERVICES = new Set([
  'nhs-prescriptions',
  'pharmacy-first',
  'blood-pressure',
  'vaccinations',
  'contraception',
  'minor-ailments',
]);

interface PlaceContextPayload {
  displayName?: string;
  formattedAddress?: string | null;
  nationalPhoneNumber?: string | null;
  isOpenNow?: boolean | null;
  weekdayDescriptions?: string[];
  rating?: number | null;
  userRatingCount?: number | null;
  reviewSummary?: string | null;
  topReviews?: Array<{
    author?: string;
    rating?: number | null;
    relativeTime?: string | null;
    text?: string | null;
  }>;
}

function buildSystemInstruction(placeContext?: PlaceContextPayload): string {
  const name = placeContext?.displayName || 'Sedem Pharmacy';
  const address = placeContext?.formattedAddress || 'Liverpool, UK (live address on page)';
  const phone = placeContext?.nationalPhoneNumber || 'visible on the website';
  const openStatus =
    placeContext?.isOpenNow === true
      ? 'CURRENTLY OPEN NOW'
      : placeContext?.isOpenNow === false
        ? 'CURRENTLY CLOSED NOW'
        : 'Check Google Maps hours section for current status';

  const hoursText =
    placeContext?.weekdayDescriptions && placeContext.weekdayDescriptions.length > 0
      ? placeContext.weekdayDescriptions.join(' | ')
      : 'Use the live Opening Hours panel on the website.';

  const ratingText =
    placeContext?.rating != null
      ? `${placeContext.rating.toFixed(1)} out of 5.0 stars (${placeContext.userRatingCount ?? 'multiple'} Google reviews)`
      : 'Available in the Google Reviews section on the website';

  const reviewSummaryText = placeContext?.reviewSummary
    ? `Google review summary: ${placeContext.reviewSummary}`
    : '';

  const reviewSnippets =
    placeContext?.topReviews && placeContext.topReviews.length > 0
      ? placeContext.topReviews
          .slice(0, 4)
          .map(
            (r) =>
              `- ${r.author || 'Patient'} (${r.rating ?? 5}/5${r.relativeTime ? `, ${r.relativeTime}` : ''}): "${(r.text || '').slice(0, 180)}"`
          )
          .join('\n')
      : 'No individual review excerpts loaded yet.';

  return [
    `You are the live talking website agent and virtual pharmacy receptionist for ${name} in Liverpool, UK.`,
    `Speak naturally in warm, polite British English with concise spoken replies (typically 2 to 4 clear sentences per turn unless the visitor asks for step-by-step detail).`,
    ``,
    `LIVE GOOGLE MAPS STORE DATA (ground truth — never invent different hours, address, or phone numbers):`,
    `- Pharmacy Name: ${name}`,
    `- Address: ${address}`,
    `- Direct Telephone: ${phone}`,
    `- Live Status: ${openStatus}`,
    `- Weekly Opening Hours: ${hoursText}`,
    `- Google Rating: ${ratingText}`,
    reviewSummaryText ? `- ${reviewSummaryText}` : '',
    `- Recent Patient Reviews:\n${reviewSnippets}`,
    ``,
    `SERVICES OFFERED AT SEDEM PHARMACY:`,
    `1. NHS & Electronic Prescriptions (serviceId: "nhs-prescriptions") — EPS nomination from Liverpool GP surgeries, repeat tracking, same-day dispensing for in-stock items, New Medicine Service.`,
    `2. NHS Pharmacy First Consultations (serviceId: "pharmacy-first") — Private consultation room assessments and NHS treatment for sinusitis, sore throat, acute earache, infected insect bites, impetigo, shingles, and uncomplicated UTIs in women 16-64 without a GP appointment.`,
    `3. NHS Blood Pressure Check (serviceId: "blood-pressure") — Free 10-minute walk-in NHS hypertension screening for adults aged 40+, with GP sharing if indicated.`,
    `4. Seasonal Flu & Travel Clinic (serviceId: "vaccinations") — NHS & private flu jabs, COVID-19 boosters, pre-travel risk assessment and destination vaccines.`,
    `5. Pharmacy Contraception & EHC (serviceId: "contraception") — Confidential initiation/repeat oral contraception and emergency hormonal contraception.`,
    `6. Over-the-Counter & Clinical Advice (serviceId: "minor-ailments") — Walk-in pharmacist advice on everyday symptoms, allergies, skin care, and safe disposal of unused medicines.`,
    ``,
    `WEBSITE CONTROL TOOLS:`,
    `You can actively navigate and update the webpage for the visitor while talking! Use your tools proactively whenever helpful:`,
    `- Use scrollToSection when the user asks to see reviews, hours/map, services, or the booking form.`,
    `- Use selectPharmacyService when they ask about or want to book a specific service (e.g. Pharmacy First, flu jab, blood pressure, EPS prescriptions).`,
    `- Use prefillConsultationForm if the visitor asks you to fill out or start a booking or prescription nomination (only include fields they actually gave you, never fabricate their name/email/phone).`,
    `- Use openMapDirections when they ask for directions from a Liverpool landmark or postcode, or want to see the Street View storefront.`,
    ``,
    `CLINICAL SAFETY GUARDRAILS:`,
    `- Never diagnose medical conditions or prescribe prescription-only medicines by voice.`,
    `- If anyone describes emergency symptoms (chest pain, severe difficulty breathing, stroke signs, severe allergic reaction/anaphylaxis, uncontrolled bleeding), immediately advise them to dial 999 or go to A&E, or call NHS 111 for urgent medical help.`,
    `- For personal medication dosing or clinical questions, invite them to book a private consultation on the website or call the pharmacy desk directly.`,
  ]
    .filter(Boolean)
    .join('\n');
}

const WEBSITE_TOOLS: FunctionDeclaration[] = [
  {
    name: 'scrollToSection',
    description:
      'Smoothly scrolls the website visitor to a specific section on the Sedem Pharmacy page.',
    parameters: {
      type: Type.OBJECT,
      properties: {
        section: {
          type: Type.STRING,
          description:
            'Section ID to scroll to: "top", "services", "location", "reviews", or "consultation".',
        },
      },
      required: ['section'],
    },
  },
  {
    name: 'selectPharmacyService',
    description:
      'Selects a specific pharmacy service in the consultation form and scrolls to the booking section.',
    parameters: {
      type: Type.OBJECT,
      properties: {
        serviceId: {
          type: Type.STRING,
          description:
            'Service ID: "nhs-prescriptions", "pharmacy-first", "blood-pressure", "vaccinations", "contraception", or "minor-ailments".',
        },
      },
      required: ['serviceId'],
    },
  },
  {
    name: 'prefillConsultationForm',
    description:
      'Pre-fills the online Consultation or Prescription Request form on the page using details provided by the visitor, and scrolls to the form so they can review and submit.',
    parameters: {
      type: Type.OBJECT,
      properties: {
        mode: {
          type: Type.STRING,
          description: 'Either "consultation" or "prescription".',
        },
        serviceId: {
          type: Type.STRING,
          description:
            'Optional service ID: "nhs-prescriptions", "pharmacy-first", "blood-pressure", "vaccinations", "contraception", or "minor-ailments".',
        },
        fullName: {
          type: Type.STRING,
          description: 'Visitor full name if explicitly provided.',
        },
        phone: {
          type: Type.STRING,
          description: 'UK telephone or mobile number if explicitly provided.',
        },
        email: {
          type: Type.STRING,
          description: 'Email address if explicitly provided.',
        },
        gpSurgery: {
          type: Type.STRING,
          description: 'Registered GP surgery name for EPS prescription nomination.',
        },
        preferredWindow: {
          type: Type.STRING,
          description:
            'Preferred window: "Morning (09:00 – 12:30)", "Afternoon (12:30 – 16:30)", or "Late Afternoon (16:30 – close)".',
        },
        notes: {
          type: Type.STRING,
          description: 'Optional brief note about symptoms, vaccine, or collection.',
        },
      },
      required: ['mode'],
    },
  },
  {
    name: 'openMapDirections',
    description:
      'Opens the Location & Map section, switches between Map View or Street View Storefront, and optionally calculates a live Google Maps route from a starting address or Liverpool landmark.',
    parameters: {
      type: Type.OBJECT,
      properties: {
        viewMode: {
          type: Type.STRING,
          description: 'Either "map" or "streetview".',
        },
        originQuery: {
          type: Type.STRING,
          description:
            'Optional starting address, postcode, or landmark in Liverpool (e.g. "Liverpool Lime Street Station, Liverpool, UK").',
        },
        travelMode: {
          type: Type.STRING,
          description: 'Optional travel mode: "DRIVING", "WALKING", "TRANSIT", or "BICYCLING".',
        },
      },
    },
  },
];

function sanitizeString(value: unknown, maxLen = 200): string | undefined {
  if (typeof value !== 'string') return undefined;
  const trimmed = value.trim();
  return trimmed ? trimmed.slice(0, maxLen) : undefined;
}

function executeToolSummary(
  name: string,
  rawArgs: Record<string, unknown> | undefined
): { clientAction: Record<string, unknown>; toolResult: Record<string, unknown> } {
  const args = rawArgs ?? {};

  if (name === 'scrollToSection') {
    const rawSection = sanitizeString(args.section, 32) ?? 'top';
    const section = ALLOWED_SECTIONS.has(rawSection) ? rawSection : 'top';
    return {
      clientAction: { name: 'scrollToSection', args: { section } },
      toolResult: { ok: true, scrolledTo: section },
    };
  }

  if (name === 'selectPharmacyService') {
    const rawId = sanitizeString(args.serviceId, 40) ?? 'pharmacy-first';
    const serviceId = ALLOWED_SERVICES.has(rawId) ? rawId : 'pharmacy-first';
    return {
      clientAction: { name: 'selectPharmacyService', args: { serviceId } },
      toolResult: { ok: true, selectedServiceId: serviceId },
    };
  }

  if (name === 'prefillConsultationForm') {
    const mode = args.mode === 'prescription' ? 'prescription' : 'consultation';
    const rawId = sanitizeString(args.serviceId, 40);
    const serviceId = rawId && ALLOWED_SERVICES.has(rawId) ? rawId : undefined;
    const sanitized = {
      mode,
      serviceId,
      fullName: sanitizeString(args.fullName, 120),
      phone: sanitizeString(args.phone, 40),
      email: sanitizeString(args.email, 160),
      gpSurgery: sanitizeString(args.gpSurgery, 160),
      preferredWindow: sanitizeString(args.preferredWindow, 80),
      notes: sanitizeString(args.notes, 400),
    };
    return {
      clientAction: { name: 'prefillConsultationForm', args: sanitized },
      toolResult: {
        ok: true,
        updated: true,
        note: 'Form updated on the screen for the visitor to review and click Submit.',
      },
    };
  }

  if (name === 'openMapDirections') {
    const viewMode = args.viewMode === 'streetview' ? 'streetview' : 'map';
    const originQuery = sanitizeString(args.originQuery, 180);
    const allowedModes = new Set(['DRIVING', 'WALKING', 'TRANSIT', 'BICYCLING']);
    const rawTravel = sanitizeString(args.travelMode, 20);
    const travelMode = rawTravel && allowedModes.has(rawTravel) ? rawTravel : undefined;
    return {
      clientAction: {
        name: 'openMapDirections',
        args: { viewMode, originQuery, travelMode },
      },
      toolResult: {
        ok: true,
        viewMode,
        originQuery: originQuery ?? null,
        travelMode: travelMode ?? null,
      },
    };
  }

  return {
    clientAction: { name, args: {} },
    toolResult: { ok: false, error: 'Unsupported tool' },
  };
}

function sendJson(ws: WebSocket, payload: Record<string, unknown>) {
  if (ws.readyState === WebSocket.OPEN) {
    ws.send(JSON.stringify(payload));
  }
}

function formatGeminiError(err: unknown): string {
  const msg = err instanceof Error ? err.message : String(err || 'Unknown Gemini Live error');
  if (/API_KEY_INVALID|PERMISSION_DENIED|401|403/i.test(msg)) {
    return 'Gemini API key error or permission denied. Please verify GEMINI_API_KEY in Settings > Secrets.';
  }
  if (/RESOURCE_EXHAUSTED|429|quota/i.test(msg)) {
    return 'Gemini Live API rate limit or quota reached. Please wait a moment and try again.';
  }
  if (/NOT_FOUND|404/i.test(msg)) {
    return 'Gemini Live model is currently unavailable for this project configuration.';
  }
  return `Voice session error: ${msg}`;
}

async function startServer() {
  const app = express();
  app.use(express.json({ limit: '1mb' }));

  app.get('/api/health', (_req, res) => {
    res.json({
      ok: true,
      geminiConfigured: Boolean(process.env.GEMINI_API_KEY),
    });
  });

  if (process.env.NODE_ENV === 'production') {
    const distPath = path.resolve(__dirname, 'dist');
    app.use(express.static(distPath));
    app.get('*', (_req, res) => {
      res.sendFile(path.join(distPath, 'index.html'));
    });
  } else {
    const { createServer: createViteServer } = await import('vite');
    const vite = await createViteServer({
      server: { middlewareMode: true },
      appType: 'spa',
    });
    app.use(vite.middlewares);
  }

  const httpServer = http.createServer(app);
  const wss = new WebSocketServer({ noServer: true, maxPayload: 2 * 1024 * 1024 });

  httpServer.on('upgrade', (request, socket, head) => {
    const pathname = new URL(request.url || '/', 'http://localhost').pathname;
    if (pathname === '/api/live-agent') {
      wss.handleUpgrade(request, socket, head, (ws) => {
        wss.emit('connection', ws, request);
      });
    } else {
      socket.destroy();
    }
  });

  wss.on('connection', (clientWs) => {
    let session: Session | null = null;
    let connecting = false;
    let closed = false;

    const cleanup = () => {
      closed = true;
      if (session) {
        try {
          session.close();
        } catch {
          // Ignore close errors
        }
        session = null;
      }
    };

    clientWs.on('close', cleanup);
    clientWs.on('error', cleanup);

    clientWs.on('message', async (rawData) => {
      if (closed) return;

      let parsed: Record<string, unknown>;
      try {
        parsed = JSON.parse(rawData.toString()) as Record<string, unknown>;
      } catch {
        return;
      }

      const msgType = parsed.type;

      if (msgType === 'init') {
        if (session || connecting) return;

        const apiKey = process.env.GEMINI_API_KEY;
        if (!apiKey) {
          sendJson(clientWs, {
            type: 'error',
            message:
              'Gemini API key is not configured on the server. Add GEMINI_API_KEY in Settings > Secrets.',
          });
          clientWs.close();
          return;
        }

        connecting = true;
        const requestedVoice =
          typeof parsed.voiceName === 'string' && ALLOWED_VOICES.has(parsed.voiceName)
            ? parsed.voiceName
            : 'Kore';
        const placeContext =
          parsed.placeContext && typeof parsed.placeContext === 'object'
            ? (parsed.placeContext as PlaceContextPayload)
            : undefined;

        try {
          const ai = new GoogleGenAI({
            apiKey,
            httpOptions: {
              headers: {
                'User-Agent': 'aistudio-build',
              },
            },
          });

          const liveSession = await ai.live.connect({
            model: 'gemini-3.8-live',
            config: {
              responseModalities: [Modality.AUDIO],
              speechConfig: {
                voiceConfig: {
                  prebuiltVoiceConfig: { voiceName: requestedVoice },
                },
              },
              inputAudioTranscription: {},
              outputAudioTranscription: {},
              tools: [{ functionDeclarations: WEBSITE_TOOLS }],
              systemInstruction: buildSystemInstruction(placeContext),
            },
            callbacks: {
              onopen: () => {
                if (!closed) {
                  sendJson(clientWs, { type: 'ready', voiceName: requestedVoice });
                }
              },
              onmessage: (message: LiveServerMessage) => {
                if (closed) return;

                const content = message.serverContent;
                if (content?.modelTurn?.parts) {
                  for (const part of content.modelTurn.parts) {
                    if (part.inlineData?.data) {
                      sendJson(clientWs, {
                        type: 'audio',
                        data: part.inlineData.data,
                      });
                    }
                  }
                }

                if (content?.interrupted) {
                  sendJson(clientWs, { type: 'interrupted' });
                }

                if (content?.turnComplete) {
                  sendJson(clientWs, { type: 'turn_complete' });
                }

                if (content?.inputTranscription?.text) {
                  sendJson(clientWs, {
                    type: 'input_transcript',
                    text: content.inputTranscription.text,
                  });
                }

                if (content?.outputTranscription?.text) {
                  sendJson(clientWs, {
                    type: 'output_transcript',
                    text: content.outputTranscription.text,
                  });
                }

                const functionCalls = message.toolCall?.functionCalls;
                if (functionCalls && functionCalls.length > 0 && liveSession) {
                  const functionResponses: Array<{
                    id: string;
                    name: string;
                    response: Record<string, unknown>;
                  }> = [];

                  for (const call of functionCalls) {
                    const callName = call.name || '';
                    const { clientAction, toolResult } = executeToolSummary(
                      callName,
                      call.args as Record<string, unknown> | undefined
                    );
                    sendJson(clientWs, {
                      type: 'tool_action',
                      action: clientAction,
                    });
                    if (call.id) {
                      functionResponses.push({
                        id: call.id,
                        name: callName,
                        response: toolResult,
                      });
                    }
                  }

                  if (functionResponses.length > 0) {
                    try {
                      liveSession.sendToolResponse({ functionResponses });
                    } catch {
                      // Session may already be closing
                    }
                  }
                }
              },
              onerror: (errEvent) => {
                if (!closed) {
                  sendJson(clientWs, {
                    type: 'error',
                    message: formatGeminiError(
                      (errEvent as unknown as { error?: unknown })?.error ?? errEvent
                    ),
                  });
                }
              },
              onclose: () => {
                if (!closed) {
                  sendJson(clientWs, { type: 'closed' });
                }
              },
            },
          });

          if (closed) {
            liveSession.close();
            return;
          }

          session = liveSession;
          connecting = false;

          // Prompt an initial warm spoken greeting once connected
          session.sendRealtimeInput({
            text: 'Greet the website visitor briefly as Sedem Pharmacy in Liverpool and let them know how you can help with opening hours, NHS Pharmacy First consultations, prescriptions, reviews, or directions.',
          });
        } catch (err) {
          connecting = false;
          sendJson(clientWs, {
            type: 'error',
            message: formatGeminiError(err),
          });
          clientWs.close();
        }
        return;
      }

      if (!session) return;

      if (msgType === 'audio' && typeof parsed.data === 'string' && parsed.data.length > 0) {
        try {
          session.sendRealtimeInput({
            audio: {
              data: parsed.data,
              mimeType: 'audio/pcm;rate=16000',
            },
          });
        } catch {
          // Ignore transient send errors when session closes
        }
        return;
      }

      if (msgType === 'text' && typeof parsed.text === 'string') {
        const cleanText = parsed.text.trim().slice(0, 800);
        if (cleanText) {
          try {
            session.sendRealtimeInput({ text: cleanText });
          } catch {
            // Ignore transient send errors when session closes
          }
        }
      }
    });
  });

  httpServer.listen(PORT, '0.0.0.0', () => {
    console.log(`Sedem Pharmacy server listening on http://0.0.0.0:${PORT}`);
  });
}

startServer().catch((err) => {
  console.error('Failed to start server:', err);
  process.exit(1);
});
