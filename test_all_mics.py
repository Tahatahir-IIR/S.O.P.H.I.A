
import speech_recognition as sr
r = sr.Recognizer()

for i, name in enumerate(sr.Microphone.list_microphone_names()):
    if 'Captain 500' in name and 'Microphone' in name:
        print(f'\n--- Testing Index {i}: {name} ---')
        try:
            m = sr.Microphone(device_index=i)
            with m as source:
                r.adjust_for_ambient_noise(source, duration=0.5)
                print('Energy:', r.energy_threshold)
                audio = r.listen(source, timeout=1.5)
                print('Got audio length:', len(audio.frame_data))
        except sr.WaitTimeoutError:
            print('Timed out (No sound over threshold)')
        except Exception as e:
            print('Error:', e)

