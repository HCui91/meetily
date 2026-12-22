import { useCallback, useEffect, useState } from 'react';
import { invoke } from '@tauri-apps/api/core';
import { toast } from 'sonner';
import { Eye, EyeOff, Loader2 } from 'lucide-react';
import { Input } from './ui/input';
import { Button } from './ui/button';
import { Label } from './ui/label';
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from './ui/select';
import { OPENAI_COMPATIBLE_PROVIDER } from '@/lib/transcription-model-readiness';

interface OpenAICompatibleSttConfig {
  endpoint: string;
  apiKey: string | null;
  model: string;
}

interface SttTestResult {
  latencyMs: number;
  text: string;
}

interface OpenAICompatibleSttSettingsProps {
  /** True when this server is the saved transcription provider. */
  isActive: boolean;
  onSaved: (model: string) => void;
}

/**
 * Settings for a transcription server with an OpenAI-compatible
 * `/audio/transcriptions` endpoint, such as a model hosted on the LAN.
 */
export function OpenAICompatibleSttSettings({ isActive, onSaved }: OpenAICompatibleSttSettingsProps) {
  const [endpoint, setEndpoint] = useState('');
  const [apiKey, setApiKey] = useState('');
  const [model, setModel] = useState('');
  const [showApiKey, setShowApiKey] = useState(false);
  const [testing, setTesting] = useState(false);
  const [saving, setSaving] = useState(false);
  const [testResult, setTestResult] = useState<{ ok: boolean; message: string } | null>(null);

  const [serverModels, setServerModels] = useState<string[]>([]);

  // Without a list, the user types the model name.
  const loadModels = useCallback(async (serverUrl: string, key: string) => {
    if (!serverUrl.trim()) {
      setServerModels([]);
      return;
    }
    try {
      setServerModels(
        await invoke<string[]>('openai_stt_list_models', { endpoint: serverUrl, apiKey: key.trim() || null })
      );
    } catch (error) {
      console.warn('Could not list the models of the transcription server:', error);
      setServerModels([]);
    }
  }, []);

  useEffect(() => {
    invoke<OpenAICompatibleSttConfig | null>('openai_stt_get_config')
      .then((config) => {
        if (!config) return;
        setEndpoint(config.endpoint);
        setApiKey(config.apiKey ?? '');
        setModel(config.model);
        loadModels(config.endpoint, config.apiKey ?? '');
      })
      .catch((error) => console.error('Failed to load transcription server settings:', error));
  }, [loadModels]);

  const currentConfig = (): OpenAICompatibleSttConfig => ({
    endpoint,
    apiKey: apiKey.trim() ? apiKey : null,
    model,
  });

  const handleTest = async () => {
    setTesting(true);
    setTestResult(null);
    try {
      const result = await invoke<SttTestResult>('openai_stt_test_connection', { config: currentConfig() });
      setTestResult({ ok: true, message: `Server answered in ${result.latencyMs} ms.` });
    } catch (error) {
      setTestResult({ ok: false, message: String(error) });
    } finally {
      setTesting(false);
    }
  };

  const handleSave = async () => {
    setSaving(true);
    try {
      const saved = await invoke<OpenAICompatibleSttConfig>('openai_stt_save_config', { config: currentConfig() });
      setEndpoint(saved.endpoint);
      setModel(saved.model);
      await invoke('api_save_transcript_config', {
        provider: OPENAI_COMPATIBLE_PROVIDER,
        model: saved.model,
        apiKey: null,
      });
      onSaved(saved.model);
      toast.success('Transcription server saved', { description: `New recordings use ${saved.model}.` });
    } catch (error) {
      toast.error('Could not save transcription server', { description: String(error) });
    } finally {
      setSaving(false);
    }
  };

  // Keep a saved model that the server no longer lists.
  const modelChoices = model && !serverModels.includes(model) ? [model, ...serverModels] : serverModels;
  const canSubmit = endpoint.trim() !== '' && model.trim() !== '' && !testing && !saving;

  return (
    <div className="mt-6 space-y-4 mx-1">
      <p className="text-sm text-gray-600">
        Speech is sent to this server as 16 kHz WAV while you record. Retranscribe and import can also use it.
        {isActive && <span className="ml-1 font-medium text-green-700">In use.</span>}
      </p>

      <div>
        <Label htmlFor="stt-endpoint" className="block text-sm font-medium text-gray-700 mb-1">
          Server URL
        </Label>
        <Input
          id="stt-endpoint"
          value={endpoint}
          onChange={(e) => setEndpoint(e.target.value)}
          onBlur={() => loadModels(endpoint, apiKey)}
          placeholder="http://192.168.1.10:9090/v1"
          autoComplete="off"
          spellCheck={false}
        />
      </div>

      <div>
        <Label htmlFor="stt-api-key" className="block text-sm font-medium text-gray-700 mb-1">
          API key (optional)
        </Label>
        <div className="relative">
          <Input
            id="stt-api-key"
            type={showApiKey ? 'text' : 'password'}
            className="pr-10"
            value={apiKey}
            onChange={(e) => setApiKey(e.target.value)}
            onBlur={() => loadModels(endpoint, apiKey)}
            autoComplete="off"
            spellCheck={false}
          />
          <Button
            type="button"
            variant="ghost"
            size="icon"
            className="absolute inset-y-0 right-0"
            onClick={() => setShowApiKey(!showApiKey)}
            title={showApiKey ? 'Hide API key' : 'Show API key'}
          >
            {showApiKey ? <EyeOff className="h-4 w-4" /> : <Eye className="h-4 w-4" />}
          </Button>
        </div>
      </div>

      <div>
        <Label htmlFor="stt-model" className="block text-sm font-medium text-gray-700 mb-1">
          Model
        </Label>
        {serverModels.length > 0 ? (
          <Select value={model} onValueChange={setModel}>
            <SelectTrigger id="stt-model">
              <SelectValue placeholder="Choose a model" />
            </SelectTrigger>
            <SelectContent>
              {modelChoices.map((name) => (
                <SelectItem key={name} value={name}>{name}</SelectItem>
              ))}
            </SelectContent>
          </Select>
        ) : (
          <Input
            id="stt-model"
            value={model}
            onChange={(e) => setModel(e.target.value)}
            placeholder="qwen3-asr-1.7b"
            autoComplete="off"
            spellCheck={false}
          />
        )}
      </div>

      <div className="flex items-center gap-2">
        <Button type="button" variant="outline" onClick={handleTest} disabled={!canSubmit}>
          {testing && <Loader2 className="mr-2 h-4 w-4 animate-spin" />}
          Test
        </Button>
        <Button type="button" onClick={handleSave} disabled={!canSubmit}>
          {saving && <Loader2 className="mr-2 h-4 w-4 animate-spin" />}
          Save and use
        </Button>
      </div>

      {testResult && (
        <p
          role="status"
          className={`text-sm break-words ${testResult.ok ? 'text-green-700' : 'text-red-600'}`}
        >
          {testResult.message}
        </p>
      )}
    </div>
  );
}
