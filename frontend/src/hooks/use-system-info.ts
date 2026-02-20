import { useState, useEffect } from 'react';
import type { SystemInfo } from '../lib/types';
import * as api from '../lib/api-client';

export function useSystemInfo() {
  const [info, setInfo] = useState<SystemInfo | null>(null);
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    api.getSystemInfo()
      .then(setInfo)
      .catch(() => {})
      .finally(() => setLoading(false));
  }, []);

  return { info, loading };
}
