import type { AudioModel } from '../../lib/types';

interface Params {
  duration: number;
  guidance_scale: number;
  num_inference_steps: number;
  negative_prompt: string;
  speaker: string;
  voice_description: string;
}

interface Props {
  activeModel: AudioModel | null;
  params: Params;
  onChange: (params: Params) => void;
}

const PARLER_SPEAKERS: { name: string; description: string }[] = [
  { name: 'Laura', description: "Laura's voice is expressive and warm, with a moderate speed and clear enunciation. The recording is of very high quality, with very clear audio." },
  { name: 'Gary', description: "Gary's voice is deep and calm, with a slow and steady delivery. The recording is very close with almost no background noise." },
  { name: 'Jon', description: "Jon's voice is monotone yet slightly fast in delivery, with a very close recording that almost has no background noise." },
  { name: 'Lea', description: "Lea's voice is bright and cheerful, with a slightly fast pace and high pitch. The recording is of very high quality, with very clear audio." },
  { name: 'Karen', description: "Karen's voice is clear and professional, with a moderate speed and neutral tone. The recording is very clean with no background noise." },
  { name: 'Rick', description: "Rick's voice is low-pitched and gravelly, with a slow, deliberate pace. The recording is of very high quality, very close-sounding." },
  { name: 'Brenda', description: "Brenda's voice is soft and gentle, with a moderate pace and warm tone. The recording is of very high quality, with very clear audio." },
  { name: 'David', description: "David's voice is articulate and confident, with a moderate speed and a slightly deep pitch. The recording is very clear with minimal background noise." },
  { name: 'Eileen', description: "Eileen's voice is slightly expressive and animated, with a moderate speed and pitch. The recording is of very high quality, with very clear audio." },
  { name: 'Jordan', description: "Jordan's voice is energetic and upbeat, with a slightly fast delivery. The recording is very close-sounding with clear audio." },
  { name: 'Mike', description: "Mike's voice is casual and relaxed, with a moderate pace and low pitch. The recording is of very high quality, with very clear audio." },
  { name: 'Yann', description: "Yann's voice is smooth and measured, with a slightly slow pace and clear enunciation. The recording has very clear audio with no noise." },
  { name: 'Joy', description: "Joy's voice is lively and expressive, with a slightly fast pace and high pitch. The recording is of very high quality, with very clear audio." },
  { name: 'James', description: "James's voice is authoritative and clear, with a moderate speed and deep pitch. The recording is very close with almost no background noise." },
  { name: 'Eric', description: "Eric's voice is friendly and conversational, with a moderate speed and natural tone. The recording is of very high quality, with very clear audio." },
  { name: 'Lauren', description: "Lauren's voice is poised and articulate, with a moderate pace and pleasant pitch. The recording is very clean with clear audio." },
  { name: 'Rose', description: "Rose's voice is warm and soothing, with a slow, gentle delivery. The recording is of very high quality, with very clear audio." },
  { name: 'Will', description: "Will's voice is clear and direct, with a slightly fast pace and moderate pitch. The recording is very close-sounding with no background noise." },
  { name: 'Jason', description: "Jason's voice is animated and expressive, with a moderate speed and natural energy. The recording is of very high quality, with very clear audio." },
  { name: 'Aaron', description: "Aaron's voice is deep and resonant, with a slow, steady delivery. The recording is very close with almost no background noise." },
  { name: 'Naomie', description: "Naomie's voice is bright and slightly animated, with a moderate pace and clear enunciation. The recording is of very high quality, with very clear audio." },
  { name: 'Alisa', description: "Alisa's voice is soft and expressive, with a slightly slow pace and warm tone. The recording is very clean with clear audio." },
  { name: 'Patrick', description: "Patrick's voice is strong and steady, with a moderate speed and a slightly deep pitch. The recording is of very high quality, with very clear audio." },
  { name: 'Jerry', description: "Jerry's voice is relaxed and easygoing, with a moderate pace and low pitch. The recording is very close-sounding with no background noise." },
  { name: 'Tina', description: "Tina's voice is cheerful and energetic, with a slightly fast pace and high pitch. The recording is of very high quality, with very clear audio." },
  { name: 'Jenna', description: "Jenna's voice is clear and pleasant, with a moderate speed and natural expressiveness. The recording is very clean with clear audio." },
  { name: 'Bill', description: "Bill's voice is calm and measured, with a slow pace and deep pitch. The recording is very close with almost no background noise." },
  { name: 'Tom', description: "Tom's voice is confident and articulate, with a moderate speed and clear delivery. The recording is of very high quality, with very clear audio." },
  { name: 'Carol', description: "Carol's voice is warm and friendly, with a moderate pace and pleasant tone. The recording is very clean with clear audio." },
  { name: 'Barbara', description: "Barbara's voice is composed and clear, with a slightly slow pace and moderate pitch. The recording is of very high quality, with very clear audio." },
  { name: 'Rebecca', description: "Rebecca's voice is expressive and slightly animated, with a moderate speed and bright tone. The recording is very close-sounding with no background noise." },
  { name: 'Anna', description: "Anna's voice is gentle and soft-spoken, with a slow pace and warm tone. The recording is of very high quality, with very clear audio." },
  { name: 'Bruce', description: "Bruce's voice is deep and commanding, with a moderate pace and strong delivery. The recording is very close with almost no background noise." },
  { name: 'Emily', description: "Emily's voice is light and expressive, with a slightly fast pace and high pitch. The recording is of very high quality, with very clear audio." },
];

function Slider({
  label,
  value,
  min,
  max,
  step,
  unit,
  onChange,
}: {
  label: string;
  value: number;
  min: number;
  max: number;
  step: number;
  unit?: string;
  onChange: (v: number) => void;
}) {
  return (
    <div>
      <div className="flex justify-between items-center mb-1">
        <label className="text-[11px] font-mono text-text-secondary">{label}</label>
        <span className="text-[11px] font-mono text-accent tabular-nums">
          {value}{unit || ''}
        </span>
      </div>
      <input
        type="range"
        min={min}
        max={max}
        step={step}
        value={value}
        onChange={(e) => onChange(parseFloat(e.target.value))}
        className="w-full"
      />
    </div>
  );
}

export function ParamPanel({ activeModel, params, onChange }: Props) {
  const isSpeech = activeModel?.category === 'speech';
  const isMusic = activeModel?.category === 'music';
  const isDiffuser = activeModel?.library === 'diffusers';
  const isParler = activeModel?.id === 'parler-tts-mini';
  const isBark = activeModel?.id?.startsWith('bark');

  // Track which Parler speaker is selected (match by description prefix)
  const selectedParlerSpeaker = isParler
    ? PARLER_SPEAKERS.find((s) => params.voice_description === s.description)?.name ?? ''
    : '';

  const handleParlerSpeakerChange = (name: string) => {
    const speaker = PARLER_SPEAKERS.find((s) => s.name === name);
    onChange({
      ...params,
      voice_description: speaker?.description ?? '',
    });
  };

  return (
    <div className="space-y-4">
      <div className="flex items-center gap-2 mb-1">
        <div className="w-1 h-3 bg-accent/50 rounded-full" />
        <h3 className="font-mono text-[10px] font-semibold tracking-widest text-text-muted uppercase">
          Parameters
        </h3>
      </div>

      {/* Duration — not applicable for Bark (auto-length from text) */}
      {!isBark && (
        <Slider
          label="Duration"
          value={params.duration}
          min={1}
          max={30}
          step={0.5}
          unit="s"
          onChange={(v) => onChange({ ...params, duration: v })}
        />
      )}

      {/* Guidance scale — for diffuser models */}
      {isDiffuser && (
        <Slider
          label="Guidance Scale"
          value={params.guidance_scale}
          min={1}
          max={15}
          step={0.5}
          onChange={(v) => onChange({ ...params, guidance_scale: v })}
        />
      )}

      {/* Inference steps — for diffuser models */}
      {isDiffuser && (
        <Slider
          label="Steps"
          value={params.num_inference_steps}
          min={5}
          max={100}
          step={5}
          onChange={(v) => onChange({ ...params, num_inference_steps: v })}
        />
      )}

      {/* Guidance scale for MusicGen */}
      {isMusic && !isDiffuser && (
        <Slider
          label="Guidance Scale"
          value={params.guidance_scale}
          min={1}
          max={10}
          step={0.5}
          onChange={(v) => onChange({ ...params, guidance_scale: v })}
        />
      )}

      {/* Negative prompt — for diffuser models */}
      {isDiffuser && (
        <div>
          <label className="text-[11px] font-mono text-text-secondary block mb-1">
            Negative Prompt
          </label>
          <input
            type="text"
            value={params.negative_prompt}
            onChange={(e) => onChange({ ...params, negative_prompt: e.target.value })}
            placeholder="low quality, noise, distortion"
            className="
              w-full px-3 py-1.5 rounded text-xs font-mono
              bg-surface-800 border border-border text-text-primary
              placeholder:text-text-muted
              focus:outline-none focus:border-accent/30
            "
          />
        </div>
      )}

      {/* Bark speaker selection */}
      {isBark && (
        <div>
          <label className="text-[11px] font-mono text-text-secondary block mb-1">
            Speaker Preset
          </label>
          <select
            value={params.speaker}
            onChange={(e) => onChange({ ...params, speaker: e.target.value })}
            className="
              w-full px-3 py-1.5 rounded text-xs font-mono
              bg-surface-800 border border-border text-text-primary
              focus:outline-none focus:border-accent/30
            "
          >
            <option value="">Default (en_speaker_6)</option>
            {Array.from({ length: 10 }, (_, i) => (
              <option key={i} value={`en_speaker_${i}`}>
                English Speaker {i}
              </option>
            ))}
            <option value="zh_speaker_0">Chinese Speaker</option>
            <option value="fr_speaker_0">French Speaker</option>
            <option value="de_speaker_0">German Speaker</option>
            <option value="es_speaker_0">Spanish Speaker</option>
            <option value="ja_speaker_0">Japanese Speaker</option>
          </select>
        </div>
      )}

      {/* Parler-TTS speaker selection */}
      {isParler && (
        <div>
          <label className="text-[11px] font-mono text-text-secondary block mb-1">
            Speaker
          </label>
          <select
            value={selectedParlerSpeaker}
            onChange={(e) => handleParlerSpeakerChange(e.target.value)}
            className="
              w-full px-3 py-1.5 rounded text-xs font-mono
              bg-surface-800 border border-border text-text-primary
              focus:outline-none focus:border-accent/30
            "
          >
            <option value="">Custom</option>
            {PARLER_SPEAKERS.map((s) => (
              <option key={s.name} value={s.name}>
                {s.name}
              </option>
            ))}
          </select>
        </div>
      )}

      {/* Parler-TTS voice description */}
      {isParler && (
        <div>
          <label className="text-[11px] font-mono text-text-secondary block mb-1">
            Voice Description
            {selectedParlerSpeaker && (
              <span className="text-text-muted ml-1">(edit to customize)</span>
            )}
          </label>
          <textarea
            value={params.voice_description}
            onChange={(e) => onChange({ ...params, voice_description: e.target.value })}
            placeholder="A clear female voice with a moderate pace, warm tone, and natural conversational style. The recording is very clean with very clear audio."
            rows={3}
            className="
              w-full px-3 py-1.5 rounded text-xs font-mono resize-none
              bg-surface-800 border border-border text-text-primary
              placeholder:text-text-muted
              focus:outline-none focus:border-accent/30
            "
          />
        </div>
      )}
    </div>
  );
}
