'use client';

import { useEffect } from 'react';
import { invoke } from '@tauri-apps/api/core';
import { listen } from '@tauri-apps/api/event';
import { toast } from 'sonner';
import { finishSpeakerLabels, isLabellingSpeakers } from '@/lib/speaker-labels';

const toastId = (meetingId: string) => `speaker-labels-${meetingId}`;

/** Shows the progress of background speaker labelling. Mounted once for the whole app. */
export function SpeakerLabelsListener() {
  useEffect(() => {
    const subscriptions = [
      listen<{ meeting_id: string; progress_percentage: number; message: string }>(
        'retranscription-progress',
        ({ payload }) => {
          if (!isLabellingSpeakers(payload.meeting_id)) return;
          toast.loading(`Adding speaker names, ${payload.progress_percentage}%`, {
            id: toastId(payload.meeting_id),
            description: payload.message,
            cancel: {
              label: 'Cancel',
              onClick: () => {
                invoke('cancel_retranscription_command').catch((error) =>
                  console.error('Failed to cancel speaker labels:', error),
                );
              },
            },
          });
        },
      ),
      listen<{ meeting_id: string }>('retranscription-complete', ({ payload }) => {
        if (!isLabellingSpeakers(payload.meeting_id)) return;
        finishSpeakerLabels(payload.meeting_id);
        toast.success('Speaker names added', {
          id: toastId(payload.meeting_id),
          description: 'The transcript now shows who spoke.',
          cancel: undefined,
          duration: 5000,
        });
      }),
      listen<{ meeting_id: string; error: string }>('retranscription-error', ({ payload }) => {
        if (!isLabellingSpeakers(payload.meeting_id)) return;
        finishSpeakerLabels(payload.meeting_id);
        const cancelled = payload.error.includes('cancelled');
        toast[cancelled ? 'info' : 'error'](
          cancelled ? 'Speaker names cancelled' : 'Could not add speaker names',
          {
            id: toastId(payload.meeting_id),
            description: cancelled ? 'The live transcript is unchanged.' : payload.error,
            cancel: undefined,
            duration: 8000,
          },
        );
      }),
    ];
    return () => {
      subscriptions.forEach((subscription) => subscription.then((unlisten) => unlisten()));
    };
  }, []);

  return null;
}
