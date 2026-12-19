# CPU எப்படி வேலை செய்யுது? Inside the Silicon Brain

கம்ப்யூட்டர் மற்றும் போன் உள்ளே இருக்கும் CPU எப்படி நொடிப் பொழுதில் பில்லியன் கணக்கான கணக்குகளைப் போடுகிறது? Fetch, Decode, Execute cycle முதல் Cache Memory வரை CPU-வின் உண்மையான செயல்பாட்டை இந்த வீடியோவில் எளிமையாகப் பார்க்கலாம்.

#CPU #TamilTech #ComputerHardware #Processor #ScarfAndBolts #TechnologyExplained

**Shorts:** How Transistors Talk in Binary; Why Cache Memory is So Fast; Does More Cores Mean More Speed?

## 1. THE BRAIN OF YOUR PHONE  ·  scene: hook

நம்ம phone-ல Instagram open பண்றப்போ இல்ல tap பண்ணி ஒரு photo எடுக்கறப்போ, fraction of a second-ல screen-ல எல்லாம் வந்து நிக்குது. இதெல்லாம் screen பண்ணுதா? இல்ல, உள்ள இருக்கிற ஒரு குட்டி chip தான் இதையெல்லாம் நடத்திட்டு இருக்கு.

## 2. MEET THE PROCESSOR  ·  scene: part

இதுதான் CPU, அதாவது Central Processing Unit. கம்ப்யூட்டர், laptop, smartphone எல்லாத்துலயும் இதுதான் மூளை. Motherboard-ஓட நடுவுல ஒரு square shape-ல உட்கார்ந்து, மொத்த system-க்கும் என்ன பண்ணனும்னு உத்தரவு போடுற boss இவர்தான்.

## 3. MICROSCOPIC POWER  ·  scene: stat

நம்ம விரல் நகம் அளவுக்கு இருக்கிற இந்த chip-க்குள்ள எவ்வளவு switches இருக்கும் தெரியுமா? கிட்டத்தட்ட 10 to 15 billion transistors இருக்கு. கண்ணால கூட பார்க்க முடியாத அளவுக்கு microscopic size-ல செதுக்கி வச்சிருக்காங்க.

## 4. BINARY LOGIC IN ACTION  ·  scene: binary

Transistor-ங்கறது வேற எதுவும் இல்ல, ஒரு electronic switch தான். Current பாஸ் ஆனா 1, block ஆனா 0. இந்த 1 மற்றும் 0 வச்சுதான் binary language உருவாகுது. நம்ம type பண்ற letters, பாக்குற video எல்லாமே இந்த switches போடுற கூட்டு கணக்கு தான்.

## 5. DATA HIGHWAY TO CPU  ·  scene: flow

நீங்க ஒரு game-ஐ click பண்ணதும், SSD-ல தூங்கிட்டு இருக்கிற data முதல்ல RAM-க்கு ஏறும். RAM-ல இருந்து CPU அடுத்தடுத்து என்ன செய்யணும்னு instructions எடுக்கும். அந்த calculations முடிஞ்சதும் frame-ஆ screen-க்கு தள்ளும்.

## 6. THE CORE ENGINE  ·  scene: cpu_core

இந்த CPU core உள்ள என்ன நடக்குது? Fetch, Decode, Execute. RAM-ல இருந்து instruction-ஐ எடுத்துட்டு வரும், அப்புறம் இது add பண்ணனுமா இல்ல subtract பண்ணனுமான்னு decode பண்ணும். கடைசியா Arithmetic Logic Unit-ல calculation-ஐ execute பண்ணும்.

## 7. THE TICK OF THE CLOCK  ·  scene: clock

இந்த fetch, decode, execute ஒரு செகண்டுக்கு எத்தனை தடவை நடக்கும் தெரியுமா? இங்கதான் Clock speed வருது. ஒரு CPU 3.5 GHz speed-ல ஓடுதுன்னா, அது ஒரு செகண்டுக்கு 350 crore தடவை இந்த cycle-ஐ முடிக்குதுன்னு அர்த்தம்.

## 8. DECATION OF SPEED  ·  scene: bars

1980s-ல வந்த ஆரம்ப கால PC வெறும் 5 MHz speed-ல ஓடுச்சு. ஆனா இன்னைக்கு நம்ம மேஜை மேல இருக்கிற சாதாரண desktop CPU கூட 4500 MHz வரைக்கும் அசால்ட்டா போகுது. யோசிச்சு பாருங்க, எவ்வளவு பெரிய பாய்ச்சல்!

## 9. MEMORY HIERARCHY  ·  scene: flow

ஆனா CPU இவ்வளவு வேகமா ஓடினாலும் ஒரு twist இருக்கு. RAM-ல இருந்து data எடுத்துட்டு வர கொஞ்சம் delay ஆகும். CPU சும்மா உட்காரக் கூடாதுன்னு, CPU-க்குள்ளயே Cache Memory-ன்னு ஒரு ultra fast memory-ஐ வச்சிருக்காங்க.

## 10. ACCESS TIME DELAY  ·  scene: bars

L1 Cache-ல data எடுக்க CPU-க்கு வெறும் 1 nanosecond தான் ஆகும். ஆனா அதே data-வை RAM-ல போய் தேடி எடுக்க 60 nanosecond வரைக்கும் ஆகும். கம்ப்யூட்டர் உலகத்துல இது ரொம்ப பெரிய gap. அதனால தேவையான data எப்பவும் cache-ல தான் இருக்கும்.

## 11. SHARING THE WORKLOAD  ·  scene: cpu_core

முன்னாடி எல்லாம் CPU-க்குள்ள ஒரே ஒரு core தான் இருக்கும். Clock speed-ஐ மட்டுமே ஏத்திக்கிட்டே போனா chip உருகிடும். அதனால engineer-கள் ஒரு smart வேலை பண்ணாங்க. ஒரே chip-க்குள்ள 4, 6, 8-ன்னு multiple cores-ஐ pack பண்ண ஆரம்பிச்சாங்க.

## 12. CORE COUNT MYTH  ·  scene: myth

நிறைய பேர் நினைக்கிறாங்க, அதிக core இருந்தாலே laptop rocket வேகத்துல பறக்கும்னு. ஆனா இது ஒரு myth. நீங்க யூஸ் பண்ற software பல core-களை பிரிச்சு வேலை செய்யத் தெரியலன்னா, அந்த extra cores சும்மாதான் வேடிக்கை பார்க்கும்.

## 13. SINGLE THREAD BOTTLENECK  ·  scene: flow

குறிப்பா சில games மற்றும் basic apps ஒரு core-ஐ மட்டுமே நம்பி run ஆகும். அப்போ single core speed அதிகமா இருந்தா தான் smooth-ஆ வேலை செய்யும். அதனால multi-core multitasking-க்கு சூப்பர், ஆனா single-core power-ம் முக்கியம்.

## 14. CPU VS GPU ARCHITECTURE  ·  scene: gpu_cores

சரி, CPU இவ்வளவு வேலை செய்யுதே, அப்ப GPU எதுக்கு? CPU ஒரு university professor மாதிரி, ரொம்ப complex calculations-ஐ வரிசையா யோசிச்சு பண்ணும். ஆனா GPU ஆயிரக்கணக்கான simple workers மாதிரி, pixels-ஐ ஒரே நேரத்தில் render பண்ணும்.

## 15. TOO HOT TO RUN FAST  ·  scene: heat

பில்லியன் கணக்கான switches விநாடிக்கு கோடிக்கணக்கான முறை மாறும்போது பயங்கரமா heat உருவாகும். Temperature 90 degree-க்கு மேல போனா, CPU தன்னைக் காப்பாத்திக்க speed-ஐ குறைச்சிக்கும். இததான் Thermal Throttling-ன்னு சொல்றோம்.

## 16. MOBILE BIG LITTLE DESIGN  ·  scene: part

நம்ம phone-ல இது இன்னும் சுவாரஸ்யமா இருக்கும். அதுல big.LITTLE architecture இருக்கும். Phone சும்மா pocket-ல இருக்கும்போது battery-ஐ மிச்சப்படுத்த efficiency cores ஓடும். கேம் விளையாடும்போது மட்டும் power-full performance cores எழும்பி வரும்.

## 17. MAINTENANCE TIP  ·  scene: tip

உங்க laptop அல்லது PC ரொம்ப lag ஆகுதா? அப்போ CPU heat தாங்காம speed-ஐ குறைச்சிருக்கலாம். வருஷத்துக்கு ஒரு முறை vents-ல இருக்கிற dust-ஐ clean பண்ணுங்க. 3 வருஷத்துக்கு ஒரு முறை thermal paste மாத்துனா CPU எப்போதுமே peak speed-ல ஓடும்.

## 18. THE SILICON ENGINE  ·  scene: recap

மொத்தத்துல CPU-ங்கறது பில்லியன் கணக்கான குட்டி switches, clock beat-க்கு ஏத்த மாதிரி instruction cycle ஓட்டுற ஒரு அசாத்தியமான silicon machine. Cache memory, multiple cores மற்றும் cooling மூணும் சேர்ந்தா தான் இது smooth-ஆ perform பண்ணும்.

## 19. THANKS FOR WATCHING  ·  scene: outro

உங்க phone அல்லது laptop-ல என்ன processor இருக்குன்னு comment-ல சொல்லுங்க! அடுத்த video-ல RAM எப்படி data-வை hold பண்ணுதுன்னு பாக்கலாம். Scarf and Bolts channel-க்கு subscribe பண்ணிடுங்க!
