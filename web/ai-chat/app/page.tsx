'use client';

import { useState } from 'react';
import VoiceAgent from './components/VoiceAgent';
import ConnectionSetup from './components/ConnectionSetup';

interface ConnectionConfig {
  serverUrl: string;
  token: string;
  roomName: string;
}

export default function Home() {
  const [connectionConfig, setConnectionConfig] = useState<ConnectionConfig | null>(null);

  const handleConnect = (config: ConnectionConfig) => {
    setConnectionConfig(config);
  };

  const handleDisconnect = () => {
    setConnectionConfig(null);
  };

  return (
    <div className="min-h-screen">
      {connectionConfig ? (
        <VoiceAgent
          serverUrl={connectionConfig.serverUrl}
          token={connectionConfig.token}
          roomName={connectionConfig.roomName}
        />
      ) : (
        <ConnectionSetup onConnect={handleConnect} />
      )}
    </div>
  );
}
