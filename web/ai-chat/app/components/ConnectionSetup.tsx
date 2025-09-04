'use client';

import { useState } from 'react';
import { Settings, Play, AlertCircle } from 'lucide-react';
import { SignJWT } from 'jose';

interface ConnectionSetupProps {
  onConnect: (config: {
    serverUrl: string;
    token: string;
    roomName: string;
  }) => void;
}

export default function ConnectionSetup({ onConnect }: ConnectionSetupProps) {
  const [serverUrl, setServerUrl] = useState('ws://localhost:7880');
  const [apiKey, setApiKey] = useState('');
  const [apiSecret, setApiSecret] = useState('');
  const [roomName, setRoomName] = useState('voice-agent-room');
  const [participantName, setParticipantName] = useState('User');
  const [isGenerating, setIsGenerating] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const generateToken = async () => {
    if (!apiKey || !apiSecret || !roomName || !participantName) {
      setError('Please fill in all required fields');
      return;
    }

    setIsGenerating(true);
    setError(null);

    try {
      // For development, we'll use a simple token generation
      // In production, this should be done on the server
      const token = await generateAccessToken();
      
      // Dispatch agent job after token generation
      await dispatchAgentJob();
      
      onConnect({
        serverUrl,
        token,
        roomName
      });
    } catch (err) {
      console.error('Token generation error:', err);
      setError(`Failed to generate token: ${String(err)}`);
    } finally {
      setIsGenerating(false);
    }
  };

  const generateAccessToken = async (): Promise<string> => {
    // Generate proper JWT token with LiveKit-compatible payload structure
    const secret = new TextEncoder().encode(apiSecret);
    const currentTime = Math.floor(Date.now() / 1000);
    
    const token = await new SignJWT({
      video: {
        room: roomName,
        roomJoin: true,
        canPublish: true,
        canSubscribe: true,
      },
      nbf: currentTime,
      iat: currentTime,
    })
      .setProtectedHeader({ alg: 'HS256', typ: 'JWT' })
      .setIssuer(apiKey)
      .setSubject(participantName)
      .setAudience('livekit')
      .setExpirationTime(currentTime + (6 * 60 * 60)) // 6 hours
      .sign(secret);
    
    return token;
  };

  const dispatchAgentJob = async (): Promise<void> => {
    try {
      console.log('Dispatching agent job for room:', roomName);
      
      // Create admin token for API access
      const secret = new TextEncoder().encode(apiSecret);
      const currentTime = Math.floor(Date.now() / 1000);
      
      const adminToken = await new SignJWT({})
        .setProtectedHeader({ alg: 'HS256', typ: 'JWT' })
        .setIssuer(apiKey)
        .setSubject('admin')
        .setAudience('livekit')
        .setExpirationTime(currentTime + 300) // 5 minutes
        .sign(secret);

      // Dispatch agent job using LiveKit API
      const livekitApiUrl = serverUrl.replace('ws://', 'http://').replace('wss://', 'https://');
      const response = await fetch(`${livekitApiUrl}/agent/job`, {
        method: 'POST',
        headers: {
          'Authorization': `Bearer ${adminToken}`,
          'Content-Type': 'application/json',
        },
        body: JSON.stringify({
          type: 'JT_ROOM',
          room: {
            name: roomName
          },
          metadata: JSON.stringify({
            agent_type: 'voice_agent',
            language: 'indonesian'
          })
        })
      });

      if (!response.ok) {
        throw new Error(`Agent dispatch failed: ${response.status} ${response.statusText}`);
      }

      const result = await response.json();
      console.log('Agent job dispatched successfully:', result);
      
    } catch (err) {
      console.warn('Agent dispatch failed (agent may auto-connect):', err);
      // Don't throw error - agent might connect automatically
    }
  };

  return (
    <div className="min-h-screen bg-gray-900 text-white flex items-center justify-center p-4">
      <div className="bg-gray-800 rounded-lg p-8 w-full max-w-md">
        <div className="flex items-center space-x-3 mb-6">
          <Settings className="w-8 h-8 text-blue-400" />
          <h1 className="text-2xl font-bold">Voice Agent Setup</h1>
        </div>

        <div className="space-y-4">
          {/* Server URL */}
          <div>
            <label className="block text-sm font-medium mb-2">
              LiveKit Server URL *
            </label>
            <input
              type="text"
              value={serverUrl}
              onChange={(e) => setServerUrl(e.target.value)}
              className="w-full px-3 py-2 bg-gray-700 border border-gray-600 rounded-lg focus:ring-2 focus:ring-blue-500 focus:border-blue-500"
              placeholder="ws://localhost:7880"
            />
          </div>

          {/* API Key */}
          <div>
            <label className="block text-sm font-medium mb-2">
              LiveKit API Key *
            </label>
            <input
              type="text"
              value={apiKey}
              onChange={(e) => setApiKey(e.target.value)}
              className="w-full px-3 py-2 bg-gray-700 border border-gray-600 rounded-lg focus:ring-2 focus:ring-blue-500 focus:border-blue-500"
              placeholder="Your LiveKit API Key"
            />
          </div>

          {/* API Secret */}
          <div>
            <label className="block text-sm font-medium mb-2">
              LiveKit API Secret *
            </label>
            <input
              type="password"
              value={apiSecret}
              onChange={(e) => setApiSecret(e.target.value)}
              className="w-full px-3 py-2 bg-gray-700 border border-gray-600 rounded-lg focus:ring-2 focus:ring-blue-500 focus:border-blue-500"
              placeholder="Your LiveKit API Secret"
            />
          </div>

          {/* Room Name */}
          <div>
            <label className="block text-sm font-medium mb-2">
              Room Name *
            </label>
            <input
              type="text"
              value={roomName}
              onChange={(e) => setRoomName(e.target.value)}
              className="w-full px-3 py-2 bg-gray-700 border border-gray-600 rounded-lg focus:ring-2 focus:ring-blue-500 focus:border-blue-500"
              placeholder="voice-agent-room"
            />
          </div>

          {/* Participant Name */}
          <div>
            <label className="block text-sm font-medium mb-2">
              Your Name *
            </label>
            <input
              type="text"
              value={participantName}
              onChange={(e) => setParticipantName(e.target.value)}
              className="w-full px-3 py-2 bg-gray-700 border border-gray-600 rounded-lg focus:ring-2 focus:ring-blue-500 focus:border-blue-500"
              placeholder="User"
            />
          </div>

          {/* Error Display */}
          {error && (
            <div className="bg-red-900 border border-red-600 p-3 rounded-lg flex items-start space-x-2">
              <AlertCircle className="w-5 h-5 text-red-400 mt-0.5 flex-shrink-0" />
              <span className="text-sm text-red-200">{error}</span>
            </div>
          )}

          {/* Connect Button */}
          <button
            onClick={generateToken}
            disabled={isGenerating || !apiKey || !apiSecret || !roomName || !participantName}
            className="w-full flex items-center justify-center space-x-2 bg-blue-600 hover:bg-blue-700 disabled:bg-gray-600 disabled:cursor-not-allowed text-white py-3 px-4 rounded-lg transition-colors"
          >
            <Play className="w-5 h-5" />
            <span>{isGenerating ? 'Connecting...' : 'Start Voice Agent'}</span>
          </button>

          {/* Instructions */}
          <div className="mt-6 p-4 bg-blue-900 rounded-lg">
            <h3 className="font-medium mb-2">Setup Instructions:</h3>
            <div className="text-sm text-blue-200 space-y-1">
              <div>1. Start LiveKit server locally</div>
              <div>2. Start the Indonesian voice agent</div>
              <div>3. Enter your LiveKit credentials above</div>
              <div>4. Click "Start Voice Agent" to connect</div>
            </div>
          </div>

          {/* Development Note */}
          <div className="mt-4 p-3 bg-green-900 border border-green-600 rounded-lg">
            <div className="flex items-start space-x-2">
              <AlertCircle className="w-4 h-4 text-green-400 mt-0.5 flex-shrink-0" />
              <div className="text-xs text-green-200">
                <strong>Secure JWT:</strong> Tokens are properly signed using HMAC-SHA256. 
                For production, consider server-side token generation for enhanced security.
              </div>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}