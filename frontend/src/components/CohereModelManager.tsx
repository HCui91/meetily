import { useCallback, useEffect, useState } from 'react';
import { invoke } from '@tauri-apps/api/core';
import { listen } from '@tauri-apps/api/event';
import { toast } from 'sonner';
import { Button } from './ui/button';
import { Switch } from './ui/switch';
import { loadAutoSpeakerLabels, saveAutoSpeakerLabels } from '@/lib/speaker-labels';
import type { RawModelInfo } from '@/hooks/useTranscriptionModels';

interface CohereModelManagerProps {
  selectedModel?: string;
  onModelSelect: (modelName: string) => void;
}

interface DownloadEvent {
  progress: number;
  downloaded_mb?: number;
  total_mb?: number;
  speed_mbps?: number;
  status: 'downloading' | 'cancelled';
}

export function CohereModelManager({ selectedModel, onModelSelect }: CohereModelManagerProps) {
  const [model, setModel] = useState<RawModelInfo | null>(null);
  const [download, setDownload] = useState<DownloadEvent | null>(null);
  const [autoLabels, setAutoLabels] = useState(loadAutoSpeakerLabels);

  const refresh = useCallback(async () => {
    try {
      const [info] = await invoke<RawModelInfo[]>('cohere_get_available_models');
      setModel(info);
    } catch (error) {
      console.error('Failed to read the Cohere model status:', error);
      toast.error('Could not read the model status', { description: String(error) });
    }
  }, []);

  useEffect(() => {
    refresh();
    const ended = () => {
      setDownload(null);
      refresh();
    };
    const subscriptions = [
      listen<DownloadEvent>('cohere-model-download-progress', ({ payload }) => {
        if (payload.status === 'cancelled') ended();
        else setDownload(payload);
      }),
      listen('cohere-model-download-complete', ended),
      listen('cohere-model-download-error', ended),
    ];
    return () => {
      subscriptions.forEach((subscription) => subscription.then((unlisten) => unlisten()));
    };
  }, [refresh]);

  const select = async (name: string) => {
    try {
      await invoke('api_save_transcript_config', { provider: 'cohere', model: name, apiKey: null });
      onModelSelect(name);
    } catch (error) {
      toast.error('Could not select the model', { description: String(error) });
    }
  };

  const startDownload = async () => {
    if (!model) return;
    setDownload({ progress: 0, status: 'downloading' });
    try {
      await invoke('cohere_download_model');
      if (await invoke<boolean>('cohere_has_available_models')) {
        toast.success('Cohere Transcribe is ready');
      }
    } catch (error) {
      toast.error('The model download failed', { description: String(error) });
    } finally {
      setDownload(null);
      refresh();
    }
  };

  const remove = async () => {
    try {
      await invoke('cohere_delete_model');
      toast.success('Model deleted');
    } catch (error) {
      toast.error('Could not delete the model', { description: String(error) });
    }
    refresh();
  };

  if (!model) return null;

  const statusProgress =
    typeof model.status === 'object' && 'Downloading' in model.status
      ? model.status.Downloading.progress
      : null;
  const progress = download?.progress ?? statusProgress;
  const isDownloading = progress !== null;
  const isAvailable = model.status === 'Available' && !isDownloading;
  const isSelected = isAvailable && selectedModel === model.name;

  return (
    <div className="space-y-4">
      <div className={`rounded-lg border p-4 ${isSelected ? 'border-blue-500 bg-blue-50' : 'border-gray-200 bg-white'}`}>
        <div className="flex items-start justify-between gap-4">
          <div>
            <h4 className="font-medium text-gray-900">Cohere Transcribe Nano</h4>
            <p className="mt-1 text-sm text-gray-600">
              Fewest errors in our tests on English meetings with European accents. Adds speaker
              names after the recording. Runs on this computer.
            </p>
            <p className="mt-1 text-xs text-gray-500">
              {(model.size_mb / 1000).toFixed(1)} GB download, with the NVIDIA speaker model
            </p>
          </div>
          <div className="flex shrink-0 gap-2">
            {isDownloading ? (
              <Button variant="outline" size="sm" onClick={() => invoke('cohere_cancel_download')}>
                Cancel
              </Button>
            ) : isAvailable ? (
              <>
                <Button size="sm" disabled={isSelected} onClick={() => select(model.name)}>
                  {isSelected ? 'Selected' : 'Use this model'}
                </Button>
                {!isSelected && (
                  <Button variant="outline" size="sm" onClick={remove}>
                    Delete
                  </Button>
                )}
              </>
            ) : (
              <Button size="sm" onClick={startDownload}>
                Download
              </Button>
            )}
          </div>
        </div>
        {isDownloading && (
          <div className="mt-3">
            <div
              role="progressbar"
              aria-label="Model download"
              aria-valuenow={progress}
              aria-valuemin={0}
              aria-valuemax={100}
              className="h-2 overflow-hidden rounded-full bg-gray-200"
            >
              <div className="h-full bg-blue-600" style={{ width: `${progress}%` }} />
            </div>
            <p className="mt-1 text-xs text-gray-600">
              {progress}%
              {download?.total_mb !== undefined &&
                `, ${Math.round(download.downloaded_mb ?? 0)} of ${Math.round(download.total_mb)} MB at ${(download.speed_mbps ?? 0).toFixed(1)} MB/s`}
            </p>
          </div>
        )}
      </div>

      <div className="flex items-center justify-between gap-4 rounded-lg border border-gray-200 bg-white p-4">
        <div>
          <label htmlFor="auto-speaker-labels" className="font-medium text-gray-900">
            Add speaker names after recording
          </label>
          <p className="mt-1 text-sm text-gray-600">
            Transcribes the recording again and replaces the live text. An hour of meeting takes
            about 6 minutes on an M2 Pro.
          </p>
        </div>
        <Switch
          id="auto-speaker-labels"
          checked={autoLabels}
          onCheckedChange={(enabled) => {
            setAutoLabels(enabled);
            saveAutoSpeakerLabels(enabled);
          }}
        />
      </div>
    </div>
  );
}
