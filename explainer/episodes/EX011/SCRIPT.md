# UPI எப்படி வெறும் 2 Seconds-ல பணத்தை மாத்துது?

ரோட்டோர டீக்கடையில QR scan பண்ணி pay பண்ணா, வெறும் 2 seconds-ல sound box எப்படி beep அடிக்குது? உங்கள் phone-ல இருந்து friend bank account-க்கு பணம் போற behind-the-scenes engineering mechanism இதோ!

#UPI #DigitalIndia #Technology #HowItWorks #Banking #NPCI #TamilTech

**Shorts:** Inside the 2-Second Transfer; Is Your UPI PIN Really Safe?; Never Enter PIN to Receive Money!

## 1. HOW UPI SENDS CASH IN 2 SECONDS  ·  scene: hook

சென்னை வெயில்ல ரோட்டோர டீக்கடையில சூடா டீ குடிச்சிட்டு, ஒரு QR code-ஐ scan பண்ணி 6 digit PIN போட்ட உடனே, அடுத்த ரெண்டே second-ல அந்த blue sound box அலறுது. நம்ம phone-ல இருந்து 20 ரூபா கட் ஆகி, கடைக்காரர் bank account-க்குள்ள எப்படி இவ்வளவு மின்னல் வேகத்துல போய் சேருது? இதுக்கு பின்னாடி ஒரு பிரம்மாண்டமான digital engineering architecture வேலை செய்யுது.

## 2. INDIA UPI VOLUME  ·  scene: stat

இந்தியா முழுக்க ஒவ்வொரு மாசமும் சுமார் 14 billion, அதாவது 1400 கோடி UPI transactions நடக்குது. ஒரு second-க்கு 5000-க்கும் மேற்பட்ட மக்கள் ஒரே நேரத்துல pay பண்றாங்க. ஆனா எந்த ஒரு confusion-ம் இல்லாம, உங்க பணம் வேற யாருக்கும் போகாம கரெக்டா கடைக்காரருக்கு போய் சேருது. இது சாதாரண விஷயம் கிடையாது.

## 3. NET BANKING VS UPI  ·  scene: compare

பத்து வருஷத்துக்கு முன்னாடி உங்கள் friend-க்கு 500 ரூபா அனுப்பணும்னா, அவரோட 16 digit account number, IFSC code வாங்கி, beneficiary add பண்ணி, அரை மணி நேரம் wait பண்ணனும். ஆனா UPI வந்தப்புறம் இது எதுவுமே தேவையில்லை. வெறும் ஒரு phone number அல்லது Virtual Payment Address இருந்தா நொடியில பணம் போயிடும்.

## 4. WHAT IS INSIDE A QR?  ·  scene: part

அந்த கடையில ஒட்டியிருக்கிற QR code-க்குள்ள எந்த மந்திரமும் இல்லை. அதுல கடைக்காரரோட VPA, அதாவது Virtual Payment Address text வடிவுல மறைஞ்சு இருக்கு. கூடவே அவங்களோட merchant code இருக்கும். உங்க phone camera அதை scan பண்ணின உடனே, அந்த alphanumeric data-வை app படிச்சு payment request-ஆ மாத்துது.

## 5. THE 2-SECOND MONEY ROUTE  ·  scene: flow

நீங்க pay குடுத்த உடனே, பணம் உங்க phone-ல இருந்து நேரா கடைக்காரர் phone-க்கு wireless-ஆ போறது இல்ல. உங்க app முதல்ல உங்க bank server-க்கு தகவல் அனுப்பும். அங்கிருந்து NPCI switch-க்கு போகும். NPCI அதை கடைக்காரரோட bank-க்கு அனுப்பும். இந்த நாலு computer-ம் milliseconds-ல பேசி முடிச்சா தான் payment successful.

## 6. UPI ARCHITECTURE STACK  ·  scene: layers

இந்த system-ல மொத்தம் நாலு முக்கிய layer வேலை செய்யுது. மேல இருக்கிற app வெறும் UI மட்டும்தான். அதுக்கு கீழ Payment Service Provider bank இருக்கு. நடுவுல NPCI என்கிற national router இருக்கு. அடிமட்டத்துல உங்க நிஜமான bank-ஓட Core Banking Server உட்கார்ந்து கணக்கு பாக்குது.

## 7. WHAT YOUR PHONE DOES  ·  scene: steps

உங்க phone-ல send பட்டன் தட்டுன உடனே, அந்த app ஒரு encrypted data packet ரெடி பண்ணுது. அதுல எவ்வளவு ரூபாய், யாருக்கு போகுது, எந்த device-ல இருந்து போகுது என்கிற digital fingerprint சேர்க்கப்படுது. 256-bit encryption இருக்கிறதுனால வழியில யாராலயும் இந்த data-வை hack பண்ண முடியாது.

## 8. DEVICE BINDING SECURITY  ·  scene: part

நீங்க கவனிச்சிருக்கலாம், bank-ல register பண்ண SIM உங்க phone-ல இல்லைனா UPI app open கூட ஆகாது. இதுக்கு பேரு SIM binding. App set up பண்ணும்போது bank-க்கு ஒரு background SMS அனுப்பி, உங்க phone-ஓட hardware token கூட அந்த SIM-ஐ பூட்டி வைக்குது. இதனால உங்க account-ஐ வேற போன்ல லாக் இன் பண்ண முடியாது.

## 9. UPI PIN SECURITY MYTH  ·  scene: myth

நிறைய பேர் நினைக்கிறாங்க, நம்ம போடுற UPI PIN-ஐ Google Pay அல்லது PhonePe அவங்க server-ல store பண்ணி வைப்பாங்கன்னு. ஆனா அது சுத்த பொய்! PIN type பண்ற keyboard screen அந்த app-ஓடதே கிடையாது. அது NPCI குடுத்த ஒரு தனி encrypted library sandbox. உங்க PIN அந்த app-க்கு தெரியவே தெரியாது.

## 10. PIN VERIFICATION TUNNEL  ·  scene: flow

நீங்க அடிக்கிற ஆறு digit PIN, உங்க phone-ல இருந்து நேரடியா உங்க bank-ல இருக்கிற Hardware Security Module, அதாவது HSM என்கிற ஒரு super-secure physical computer box-க்கு தான் போகுது. அங்க balance இருக்கா, PIN சரியான்னு check பண்ணிட்டு, bank ஒரு cryptographic approval green signal கொடுக்குது.

## 11. LATENCY BREAKDOWN  ·  scene: stat

இந்த ரெண்டு second எப்படி பிரியுது தெரியுமா? போன்ல இருந்து உங்க bank போறதுக்கு 400 millisecond. NPCI switch route பண்ண 200 millisecond. கடைக்காரர் bank கணக்குல debit/credit update ஆக 800 millisecond. sound box-க்கு notification வர 600 millisecond. மொத்த வேலையும் 2000 millisecond-க்குள்ள முடிஞ்சிருது!

## 12. THE CENTRAL ENGINE  ·  scene: part

இதுல முக்கியமான ஹீரோ NPCI, அதாவது National Payments Corporation of India. இந்தியாவில் இருக்கிற 500-க்கும் மேற்பட்ட bank-களையும் ஒண்ணா இணைக்கிற central router இதுதான். HDFC bank-ஓட system-க்கும், SBI bank-ஓட system-க்கும் நடுவுல interpreter-ஆ நின்னு வேகமா data-வை பரிமாறிக்குது.

## 13. TWO-PHASE COMMIT PROTOCOL  ·  scene: cycle

Computer engineering-ல ACID compliance அப்படின்னு ஒரு rule இருக்கு. அதாவது transaction ரெண்டு பக்கமும் முழுசா நடக்கணும், இல்லனா நடக்கவே கூடாது. உங்க account-ல பணம் குறைஞ்சா, 100% அவர் account-ல ஏறணும். நடுவுல network கட் ஆனா, system உடனே transaction rollback பண்ணி பணத்தை உங்களுக்கே திருப்பி கொடுத்துரும்.

## 14. WHAT IF A BANK FAILS?  ·  scene: compare

ஆனா சில நேரம் உங்க போன்ல பணம் cut ஆயிடும், ஆனா கடைக்காரருக்கு போகாது. ஏன்? Receiver bank server ரொம்ப busy-ஆ இருந்தா timeout ஆகிடும். அப்போ NPCI automated reconciliation run பண்ணி, 48 hours-க்குள்ள அந்த பணத்தை auto-refund பண்ண வைக்கும். பணம் காத்துல தொங்காது.

## 15. PAYMENT SPEED COMPARISON  ·  scene: bars

பழைய காலத்துல ஒரு cheque clear ஆக 1,72,800 seconds, அதாவது ரெண்டு நாள் ஆகும். NEFT வர 7,200 seconds ஆகும். ஆனா UPI வெறும் 2 seconds-ல முடிஞ்சிடுது! அமெரிக்கா, யுரோப் நாடுகளை விட இந்தியாவுல இருக்கிற இந்த real-time retail payment system ரொம்பவே advanced ஆனது.

## 16. GOLDEN RULE OF UPI  ·  scene: tip

இங்க ஒரு முக்கியமான safety tip! உங்க account-க்கு யாராவது பணம் அனுப்பணும்னா, நீங்க PIN அடிக்கவே தேவையில்லை. யாராவது OLX-ல இருந்தோ இல்ல lottery-ல இருந்தோ போன் பண்ணி, பணம் அனுப்ப PIN போடுங்கன்னு சொன்னா அது 100% scam! PIN அடிச்சா உங்கள் account-ல இருந்து பணம் வெளிய தான் போகும்.

## 17. JOURNEY OF UPI  ·  scene: timeline

2016-ல வெறும் 21 bank-களோட ஆரம்பிச்ச இந்த UPI project, இன்னைக்கு France-ல இருக்கிற Eiffel Tower ticket counter வரைக்கும் பரவியிருக்கு. Singapore, Dubai, Sri Lanka-க்கு போனா கூட நம்ம Indian bank account UPI scan பண்ணி pay பண்ண முடியும்.

## 18. NIGHT NET SETTLEMENT  ·  scene: flow

ஆனா இதுல ஒரு சுவாரஸ்யமான twist இருக்கு! அந்த 2 second-ல bank-களுக்கு இடையே நிஜமான பணம் மாறிக்காது! NPCI ஒரு digital ledger-ல கணக்கு எழுதி வைக்கும். ராத்திரி நேரத்துல மொத்தமா கணக்கு பாத்து, RBI-யோட RTGS system மூலமா net balance-ஐ bank-கள் தங்களுக்குள்ள settle பண்ணிக்கும்.

## 19. HOW UPI WORKS SUMMARY  ·  scene: recap

சுருக்கமா சொன்னா, உங்க phone-ஓட SIM token security, encrypted MPIN, NPCI-யோட lightning router, அப்புறம் Core Banking System. இந்த நாலும் ஒண்ணா சேர்ந்து ஒரே rhythm-ல sync ஆகி வேலை செய்யறதுனால தான், அந்த சில்லறை காசு sound box சத்தம் உடனே கேக்குது.

## 20. WHICH SYSTEM TO UNPACK NEXT?  ·  scene: outro

நீங்க கடைசியா எப்போ wallet தொறந்து ரொக்கப் பணம் கொடுத்து பொருள் வாங்குனீங்கன்னு ஞாபகம் இருக்கா? Comment-ல சொல்லுங்க! அடுத்ததா tollgate FASTag எப்படி வேலை செய்யுதுன்னு பாக்கலாமா, இல்ல ATM machine பத்தி பாக்கலாமா? Scarf and Bolts channel-க்கு subscribe பண்ணிட்டு stay tuned!
