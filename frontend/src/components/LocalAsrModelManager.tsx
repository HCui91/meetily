import { useCallback, useEffect, useState } from 'react';
import { invoke } from '@tauri-apps/api/core';
import { listen } from '@tauri-apps/api/event';
import { toast } from 'sonner';
import { Button } from './ui/button';
import { getLocalAsrModelDisplay, type LocalAsrProvider } from '@/lib/local-asr';
import type { RawModelInfo } from '@/hooks/useTranscriptionModels';

interface LocalAsrModelManagerProps {
  provider: LocalAsrProvider;
  selectedModel?: string;
  onModelSelect: (modelName: string) => void;
}

interface DownloadEvent {
  modelName: string;
  progress: number;
  downloaded_mb?: number;
  total_mb?: number;
  speed_mbps?: number;
  status: 'downloading' | 'cancelled';
}

export function LocalAsrModelManager({ provider, selectedModel, onModelSelect }: LocalAsrModelManagerProps) {
  const [models, setModels] = useState<RawModelInfo[]>([]);
  // One download runs at a time.
  const [download, setDownload] = useState<DownloadEvent | null>(null);

  const refresh = useCallback(async () => {
    try {
      setModels(await invoke<RawModelInfo[]>('local_asr_get_available_models', { provider }));
    } catch (error) {
      console.error('Failed to read the model status:', error);
      toast.error('Could not read the model status', { description: String(error) });
    }
  }, [provider]);

  useEffect(() => {
    refresh();
    const ended = () => {
      setDownload(null);
      refresh();
    };
    const subscriptions = [
      listen<DownloadEvent>('local-asr-model-download-progress', ({ payload }) => {
        if (payload.status === 'cancelled') ended();
        else setDownload(payload);
      }),
      listen('local-asr-model-download-complete', ended),
      listen('local-asr-model-download-error', ended),
    ];
    return () => {
      subscriptions.forEach((subscription) => subscription.then((unlisten) => unlisten()));
    };
  }, [refresh]);

  const select = async (name: string) => {
    try {
      await invoke('api_save_transcript_config', { provider, model: name, apiKey: null });
      onModelSelect(name);
    } catch (error) {
      toast.error('Could not select the model', { description: String(error) });
    }
  };

  const startDownload = async (name: string) => {
    setDownload({ modelName: name, progress: 0, status: 'downloading' });
    try {
      await invoke('local_asr_download_model', { modelName: name });
      const updated = await invoke<RawModelInfo[]>('local_asr_get_available_models', { provider });
      if (updated.some((model) => model.name === name && model.status === 'Available')) {
        toast.success(`${getLocalAsrModelDisplay(name).title} is ready`);
      }
    } catch (error) {
      toast.error('The model download failed', { description: String(error) });
    } finally {
      setDownload(null);
      refresh();
    }
  };

  const remove = async (name: string) => {
    try {
      await invoke('local_asr_delete_model', { modelName: name });
      toast.success('Model deleted');
    } catch (error) {
      toast.error('Could not delete the model', { description: String(error) });
    }
    refresh();
  };

  const isAnyDownloading =
    download !== null ||
    models.some((model) => typeof model.status === 'object' && 'Downloading' in model.status);

  return (
    <div className="space-y-4">
      {models.map((model) => {
        const { title, description } = getLocalAsrModelDisplay(model.name);
        const event = download?.modelName === model.name ? download : null;
        const statusProgress =
          typeof model.status === 'object' && 'Downloading' in model.status
            ? model.status.Downloading.progress
            : null;
        const progress = event?.progress ?? statusProgress;
        const isDownloading = progress !== null;
        const isAvailable = model.status === 'Available' && !isDownloading;
        const isSelected = isAvailable && selectedModel === model.name;

        return (
          <div
            key={model.name}
            className={`rounded-lg border p-4 ${isSelected ? 'border-blue-500 bg-blue-50' : 'border-gray-200 bg-white'}`}
          >
            <div className="flex items-start justify-between gap-4">
              <div>
                <h4 className="font-medium text-gray-900">{title}</h4>
                <p className="mt-1 text-sm text-gray-600">{description}</p>
                <p className="mt-1 text-xs text-gray-500">
                  {(model.size_mb / 1000).toFixed(1)} GB download
                </p>
              </div>
              <div className="flex shrink-0 gap-2">
                {isDownloading ? (
                  <Button variant="outline" size="sm" onClick={() => invoke('local_asr_cancel_download')}>
                    Cancel
                  </Button>
                ) : isAvailable ? (
                  <>
                    <Button size="sm" disabled={isSelected} onClick={() => select(model.name)}>
                      {isSelected ? 'Selected' : 'Use this model'}
                    </Button>
                    {!isSelected && (
                      <Button variant="outline" size="sm" onClick={() => remove(model.name)}>
                        Delete
                      </Button>
                    )}
                  </>
                ) : (
                  <Button size="sm" disabled={isAnyDownloading} onClick={() => startDownload(model.name)}>
                    Download
                  </Button>
                )}
              </div>
            </div>
            {isDownloading && (
              <div className="mt-3">
                <div
                  role="progressbar"
                  aria-label={`${title} download`}
                  aria-valuenow={progress}
                  aria-valuemin={0}
                  aria-valuemax={100}
                  className="h-2 overflow-hidden rounded-full bg-gray-200"
                >
                  <div className="h-full bg-blue-600" style={{ width: `${progress}%` }} />
                </div>
                <p className="mt-1 text-xs text-gray-600">
                  {progress}%
                  {event?.total_mb !== undefined &&
                    `, ${Math.round(event.downloaded_mb ?? 0)} of ${Math.round(event.total_mb)} MB at ${(event.speed_mbps ?? 0).toFixed(1)} MB/s`}
                </p>
              </div>
            )}
          </div>
        );
      })}
    </div>
  );
}
