'use client';

import { useState, useEffect, useRef } from 'react';
import { 
  Room, 
  RoomEvent, 
  LocalParticipant,
  RemoteParticipant,
  Track,
  AudioTrack,
  ConnectionState
} from 'livekit-client';
import { 
  Mic, 
  MicOff, 
  Volume2, 
  VolumeX, 
  Phone, 
  PhoneOff,
  Settings,
  Activity,
  MessageCircle
} from 'lucide-react';

interface VoiceAgentProps {
  serverUrl: string;
  token: string;
  roomName: string;
}

export default function VoiceAgent({ serverUrl, token, roomName }: VoiceAgentProps) {
  const [room, setRoom] = useState<Room | null>(null);
  const [isConnected, setIsConnected] = useState(false);
  const [isConnecting, setIsConnecting] = useState(false);
  const [isMuted, setIsMuted] = useState(false);
  const [isSpeakerMuted, setIsSpeakerMuted] = useState(false);
  const [isAgentSpeaking, setIsAgentSpeaking] = useState(false);
  const [connectionState, setConnectionState] = useState<ConnectionState>(ConnectionState.Disconnected);
  const [transcription, setTranscription] = useState<string>('');
  const [conversation, setConversation] = useState<Array<{type: 'user' | 'agent', text: string, timestamp: Date}>>([]);
  const [error, setError] = useState<string | null>(null);
  
  const audioElementRef = useRef<HTMLAudioElement | null>(null);
  const roomRef = useRef<Room | null>(null);

  // Initialize room and event handlers
  useEffect(() => {
    const newRoom = new Room({
      adaptiveStream: true,
      dynacast: true,
    });

    roomRef.current = newRoom;
    setRoom(newRoom);

    // Connection state handler
    newRoom.on(RoomEvent.ConnectionStateChanged, (state: ConnectionState) => {
      setConnectionState(state);
      setIsConnected(state === ConnectionState.Connected);
      if (state === ConnectionState.Disconnected) {
        setIsConnecting(false);
      }
    });

    // Participant joined/left handlers
    newRoom.on(RoomEvent.ParticipantConnected, (participant: RemoteParticipant) => {
      console.log('=== PARTICIPANT CONNECTED ===');
      console.log('Participant identity:', participant.identity);
      console.log('Participant metadata:', participant.metadata);
      console.log('Audio track publications:', participant.audioTrackPublications.size);
      setupParticipantAudio(participant);
    });

    newRoom.on(RoomEvent.ParticipantDisconnected, (participant: RemoteParticipant) => {
      console.log('Participant disconnected:', participant.identity);
    });

    // Track handlers - Let LiveKit handle audio automatically
    newRoom.on(RoomEvent.TrackSubscribed, (track: Track, publication, participant: RemoteParticipant) => {
      console.log('=== TRACK SUBSCRIBED DEBUG ===');
      console.log('Track kind:', track.kind);
      console.log('Participant:', participant.identity);
      console.log('Publication:', publication);
      console.log('Track source:', publication.source);
      
      if (track.kind === Track.Kind.Audio) {
        const audioTrack = track as AudioTrack;
        console.log('Processing audio track from:', participant.identity);
        
        // Let LiveKit handle WebRTC audio automatically
        const audioElement = audioTrack.attach();
        audioElement.autoplay = true;
        audioElement.volume = isSpeakerMuted ? 0 : 1;
        audioElementRef.current = audioElement;
        
        // Add event listeners for debugging
        audioElement.addEventListener('play', () => {
          console.log('Audio element started playing');
        });
        audioElement.addEventListener('error', (e) => {
          console.error('Audio element error:', e);
        });
        audioElement.addEventListener('loadstart', () => {
          console.log('Audio element started loading');
        });
        
        // Add to DOM for playback
        document.body.appendChild(audioElement);
        console.log('Audio track attached and added to DOM with volume:', audioElement.volume);
      }
    });

    newRoom.on(RoomEvent.TrackUnsubscribed, (track: Track) => {
      console.log('Track unsubscribed:', track.kind);
      track.detach();
    });

    // Modern LiveKit transcript handling via text streams
    newRoom.registerTextStreamHandler('lk.transcription', async (reader, participantInfo) => {
      try {
        const message = await reader.readAll();
        console.log('=== TRANSCRIPTION STREAM DEBUG ===');
        console.log('Participant:', participantInfo.identity);
        console.log('Message:', message);
        console.log('Reader info:', reader.info);
        console.log('Attributes:', reader.info.attributes);
        console.log('Local participant identity:', newRoom.localParticipant.identity);
        
        // Handle agent transcriptions - agent responses may not have lk.transcribed_track_id
        if (participantInfo.identity !== newRoom.localParticipant.identity) {
          console.log('Adding agent message to conversation:', message);
          addToConversation('agent', message);
        } else {
          console.log('Skipping message from local participant');
        }
      } catch (error) {
        console.error('Error handling transcription stream:', error);
      }
    });

    // Handle chat messages (user input)
    newRoom.registerTextStreamHandler('lk.chat', async (reader, participantInfo) => {
      try {
        const message = await reader.readAll();
        console.log('=== CHAT STREAM DEBUG ===');
        console.log('Participant:', participantInfo.identity);
        console.log('Message:', message);
        console.log('Reader info:', reader.info);
        
        // This would be user messages sent via text
        if (participantInfo.identity !== newRoom.localParticipant.identity) {
          console.log('Adding chat message to conversation:', message);
          addToConversation('user', message);
        }
      } catch (error) {
        console.error('Error handling chat stream:', error);
      }
    });

    // Audio level handlers for detecting agent speech
    newRoom.on(RoomEvent.AudioPlaybackStatusChanged, () => {
      setIsAgentSpeaking(true);
      setTimeout(() => setIsAgentSpeaking(false), 100);
    });

    // Error handler
    newRoom.on(RoomEvent.Disconnected, (reason) => {
      console.log('Room disconnected:', reason);
      setError(`Disconnected: ${reason}`);
    });

    return () => {
      newRoom.disconnect();
      if (audioElementRef.current) {
        audioElementRef.current.remove();
      }
    };
  }, [isSpeakerMuted]);

  const setupParticipantAudio = (participant: RemoteParticipant) => {
    console.log('Setting up audio for participant:', participant.identity);
    participant.audioTrackPublications.forEach((publication) => {
      if (publication.track) {
        const audioTrack = publication.track as AudioTrack;
        const audioElement = audioTrack.attach();
        audioElement.autoplay = true;
        audioElement.volume = isSpeakerMuted ? 0 : 1;
        audioElementRef.current = audioElement;
        document.body.appendChild(audioElement);
        console.log('Audio element created and attached for participant:', participant.identity);
      }
    });
  };

  const connectToRoom = async () => {
    if (!room || isConnecting) return;

    setIsConnecting(true);
    setError(null);

    try {
      await room.connect(serverUrl, token);
      
      // Enable microphone
      await room.localParticipant.setMicrophoneEnabled(true);
      
      console.log('Connected to room:', roomName);
      addToConversation('system', 'Connected to voice agent');
      
    } catch (err) {
      console.error('Failed to connect:', err);
      setError(`Failed to connect: ${err instanceof Error ? err.message : 'Unknown error'}`);
      setIsConnecting(false);
    }
  };

  const disconnectFromRoom = () => {
    if (room) {
      room.disconnect();
      setConversation([]);
      setTranscription('');
    }
  };

  const toggleMicrophone = async () => {
    if (!room?.localParticipant) return;

    try {
      if (isMuted) {
        await room.localParticipant.setMicrophoneEnabled(true);
      } else {
        await room.localParticipant.setMicrophoneEnabled(false);
      }
      setIsMuted(!isMuted);
    } catch (err) {
      console.error('Failed to toggle microphone:', err);
      setError('Failed to toggle microphone');
    }
  };

  const toggleSpeaker = () => {
    setIsSpeakerMuted(!isSpeakerMuted);
    if (audioElementRef.current) {
      audioElementRef.current.volume = isSpeakerMuted ? 1 : 0;
    }
  };

  const addToConversation = (type: 'user' | 'agent' | 'system', text: string) => {
    setConversation(prev => [...prev, {
      type: type as 'user' | 'agent',
      text,
      timestamp: new Date()
    }]);
  };

  const getConnectionStatusColor = () => {
    switch (connectionState) {
      case ConnectionState.Connected:
        return 'text-green-500';
      case ConnectionState.Connecting:
        return 'text-yellow-500';
      case ConnectionState.Reconnecting:
        return 'text-orange-500';
      default:
        return 'text-red-500';
    }
  };

  const getConnectionStatusText = () => {
    switch (connectionState) {
      case ConnectionState.Connected:
        return 'Connected';
      case ConnectionState.Connecting:
        return 'Connecting...';
      case ConnectionState.Reconnecting:
        return 'Reconnecting...';
      default:
        return 'Disconnected';
    }
  };

  return (
    <div className="flex flex-col h-screen bg-gray-900 text-white">
      {/* Header */}
      <div className="bg-gray-800 p-4 border-b border-gray-700">
        <div className="flex items-center justify-between">
          <div className="flex items-center space-x-3">
            <div className="flex items-center space-x-2">
              <Activity className={`w-5 h-5 ${getConnectionStatusColor()}`} />
              <span className={`text-sm font-medium ${getConnectionStatusColor()}`}>
                {getConnectionStatusText()}
              </span>
            </div>
            {isAgentSpeaking && (
              <div className="flex items-center space-x-1 text-blue-400">
                <Volume2 className="w-4 h-4" />
                <span className="text-sm">Agent Speaking</span>
              </div>
            )}
          </div>
          <div className="text-lg font-semibold">Indonesian Voice Agent</div>
        </div>
      </div>

      {/* Main Content */}
      <div className="flex-1 flex">
        {/* Conversation Area */}
        <div className="flex-1 flex flex-col">
          <div className="flex-1 overflow-y-auto p-4">
            {conversation.length === 0 ? (
              <div className="flex items-center justify-center h-full text-gray-400">
                <div className="text-center">
                  <MessageCircle className="w-12 h-12 mx-auto mb-4 opacity-50" />
                  <p>Connect to start conversation with the voice agent</p>
                  <p className="text-sm mt-2">The agent can help answer questions using the knowledge base</p>
                </div>
              </div>
            ) : (
              <div className="space-y-4">
                {conversation.map((msg, index) => (
                  <div
                    key={index}
                    className={`flex ${msg.type === 'user' ? 'justify-end' : 'justify-start'}`}
                  >
                    <div
                      className={`max-w-xs lg:max-w-md px-4 py-2 rounded-lg ${
                        msg.type === 'user'
                          ? 'bg-blue-600 text-white'
                          : 'bg-gray-700 text-gray-100'
                      }`}
                    >
                      <p className="text-sm">{msg.text}</p>
                      <p className="text-xs opacity-70 mt-1">
                        {msg.timestamp.toLocaleTimeString()}
                      </p>
                    </div>
                  </div>
                ))}
              </div>
            )}
          </div>

          {/* Live Transcription */}
          {transcription && (
            <div className="bg-gray-800 p-3 border-t border-gray-700">
              <div className="text-sm text-gray-300">
                <span className="text-blue-400">Transcribing:</span> {transcription}
              </div>
            </div>
          )}
        </div>

        {/* Control Panel */}
        <div className="w-80 bg-gray-800 border-l border-gray-700 p-4">
          <h3 className="text-lg font-semibold mb-4">Voice Controls</h3>
          
          {/* Connection Controls */}
          <div className="space-y-3 mb-6">
            {!isConnected ? (
              <button
                onClick={connectToRoom}
                disabled={isConnecting}
                className="w-full flex items-center justify-center space-x-2 bg-green-600 hover:bg-green-700 disabled:bg-gray-600 text-white py-3 px-4 rounded-lg transition-colors"
              >
                <Phone className="w-5 h-5" />
                <span>{isConnecting ? 'Connecting...' : 'Connect to Agent'}</span>
              </button>
            ) : (
              <button
                onClick={disconnectFromRoom}
                className="w-full flex items-center justify-center space-x-2 bg-red-600 hover:bg-red-700 text-white py-3 px-4 rounded-lg transition-colors"
              >
                <PhoneOff className="w-5 h-5" />
                <span>Disconnect</span>
              </button>
            )}
          </div>

          {/* Audio Controls */}
          <div className="space-y-3 mb-6">
            <button
              onClick={toggleMicrophone}
              disabled={!isConnected}
              className={`w-full flex items-center justify-center space-x-2 py-3 px-4 rounded-lg transition-colors ${
                isMuted
                  ? 'bg-red-600 hover:bg-red-700'
                  : 'bg-gray-600 hover:bg-gray-700'
              } disabled:bg-gray-700 disabled:opacity-50`}
            >
              {isMuted ? <MicOff className="w-5 h-5" /> : <Mic className="w-5 h-5" />}
              <span>{isMuted ? 'Unmute' : 'Mute'}</span>
            </button>

            <button
              onClick={toggleSpeaker}
              disabled={!isConnected}
              className={`w-full flex items-center justify-center space-x-2 py-3 px-4 rounded-lg transition-colors ${
                isSpeakerMuted
                  ? 'bg-red-600 hover:bg-red-700'
                  : 'bg-gray-600 hover:bg-gray-700'
              } disabled:bg-gray-700 disabled:opacity-50`}
            >
              {isSpeakerMuted ? <VolumeX className="w-5 h-5" /> : <Volume2 className="w-5 h-5" />}
              <span>{isSpeakerMuted ? 'Unmute Speaker' : 'Mute Speaker'}</span>
            </button>
          </div>

          {/* Status Information */}
          <div className="space-y-3 text-sm">
            <div className="bg-gray-700 p-3 rounded-lg">
              <h4 className="font-medium mb-2">Connection Status</h4>
              <div className="space-y-1 text-gray-300">
                <div>Room: {roomName}</div>
                <div>State: {getConnectionStatusText()}</div>
                <div>Microphone: {isMuted ? 'Muted' : 'Active'}</div>
                <div>Speaker: {isSpeakerMuted ? 'Muted' : 'Active'}</div>
              </div>
            </div>

            {/* Instructions */}
            <div className="bg-blue-900 p-3 rounded-lg">
              <h4 className="font-medium mb-2">Instructions</h4>
              <div className="space-y-1 text-blue-200 text-xs">
                <div>• Click "Connect to Agent" to start</div>
                <div>• Speak in Indonesian for best results</div>
                <div>• The agent has access to knowledge base</div>
                <div>• Use mute controls as needed</div>
              </div>
            </div>
          </div>
        </div>
      </div>

      {/* Error Display */}
      {error && (
        <div className="bg-red-600 p-3 border-t border-red-500">
          <div className="flex items-center justify-between">
            <span className="text-sm">{error}</span>
            <button
              onClick={() => setError(null)}
              className="text-red-200 hover:text-white"
            >
              ×
            </button>
          </div>
        </div>
      )}
    </div>
  );
}